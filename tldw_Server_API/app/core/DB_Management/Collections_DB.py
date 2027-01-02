"""
Collections_DB - Persistence for Content Collections feature slices.

Scope:
- Output Templates (CRUD + lookup for preview)
- Reading Highlights (CRUD + maintenance helpers)

Notes:
- Uses DatabaseBackendFactory to support SQLite (default) and future PG.
- Stores data in the per-user Media database by default to colocate content artifacts.
- All methods are idempotent and should avoid raising on existing schema.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import re
import threading
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import UUID, uuid4

from loguru import logger
from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from tldw_Server_API.app.core.Collections.utils import (
    build_highlight_context,
    find_highlight_span,
    hash_text_sha256,
)
from tldw_Server_API.app.core.config import load_comprehensive_config, settings
from tldw_Server_API.app.core.DB_Management import personal_collections, reading_bookmark_store, reading_content_schema
from tldw_Server_API.app.core.DB_Management.content_backend import (
    backend_target_key,
    get_content_backend,
    load_content_db_settings,
)
from tldw_Server_API.app.core.DB_Management.file_export_handoffs import (
    FILE_EXPORT_DISCOVERY_PREDICATE,
    FILE_EXPORT_HANDOFF_PG_ACCESS,
    FILE_EXPORT_HANDOFF_SCHEMA,
    FILE_EXPORT_OWNER_QUERY,
)
from tldw_Server_API.app.core.DB_Management.presentation_render_removals import (
    ensure_render_removals,
    render_removals_ready,
)
from tldw_Server_API.app.core.DB_Management.schema_once import ensure_once
from tldw_Server_API.app.core.DB_Management.scope_context import get_scope
from tldw_Server_API.app.core.DB_Management.tag_identity import (
    COLLECTION_TAGS,
    ensure_tag_identity,
    ensure_tag_ids,
    match_tag_ids,
    tags_containing,
)
from tldw_Server_API.app.core.DB_Management.watchlist_enrichment_index import INDEX_NAME as _ENRICHMENT_INDEX
from tldw_Server_API.app.core.DB_Management.watchlist_enrichment_index import ensure_pending_index
from tldw_Server_API.app.core.exceptions import (
    InvalidStorageUserIdError,
    StoragePathValidationError,
    StorageUnavailableError,
)
from tldw_Server_API.app.core.testing import is_truthy
from tldw_Server_API.app.core.Utils.iso_datetime import parse_iso_utc
from tldw_Server_API.app.core.Utils.keyword_identity import dedupe_keywords, normalize_keyword_identity
from tldw_Server_API.app.core.Utils.reminder_schedule import build_reminder_trigger
from tldw_Server_API.app.core.Watchlists import template_store

from .backends.base import BackendType, DatabaseBackend, DatabaseConfig, DatabaseError, UniqueConstraintError
from .backends.factory import (
    DatabaseBackendFactory,
    is_factory_managed_backend,
    release_managed_backend,
)
from .backends.pg_rls_policies import (
    COLLECTIONS_LEDGER_OWNER,
    COLLECTIONS_OWNER_TABLES,
    QUICK_INGEST_PLAN_TABLES,
    build_collections_owner_rls_sql,
    build_quick_ingest_plan_rls_sql,
)
from .backends.query_utils import prepare_backend_statement
from .db_path_utils import DatabasePaths, normalize_output_storage_filename
from .watchlist_output_versions import (
    allocate_output_version,
    ensure_output_versions,
    output_versions_ready,
)
from .watchlist_reader_schema import ensure_collection_reader_schema
from .watchlist_reader_state import ReaderConflict


class FileExportChanged(DatabaseError):
    """Another publication already replaced the export a caller observed."""


@dataclass(frozen=True)
class FileExportRef:
    """Identity of one observed physical export, including pre-generation rows."""

    file_id: int
    storage_path: str | None
    generation: str
    expires_at: str | None = None

    @classmethod
    def from_record(cls, row: dict[str, Any]) -> FileExportRef:
        return cls(row["id"], row["export_storage_path"], row["export_generation"], row["export_expires_at"])


_DEFAULT_EXPORT_RECOVERY_TTL_SECONDS = 900
_OUTPUT_DELIVERY_ISSUE_STATUSES = frozenset({"failed", "error", "partial", "warning"})


def _escape_output_like_literal(value: str) -> str:
    """Escape SQL LIKE metacharacters using backslash as the escape char."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalize_output_delivery_status_targets(delivery_status: str | None) -> frozenset[str] | None:
    """Normalize a delivery_status filter string into target lowercase status values."""
    if delivery_status is None:
        return None
    targets: set[str] = set()
    for raw_status in str(delivery_status).split(","):
        status_name = raw_status.strip().lower()
        if not status_name:
            continue
        if status_name == "issues":
            targets.update(_OUTPUT_DELIVERY_ISSUE_STATUSES)
        else:
            targets.add(status_name)
    return frozenset(targets) if targets else None


def _output_metadata_matches_delivery_status(
    metadata_json: str | None,
    target_statuses: frozenset[str],
    *,
    expected_origin: str | None = None,
    expected_presentation_id: str | None = None,
) -> bool:
    """Return True when output metadata_json contains a delivery matching target_statuses."""
    if not metadata_json:
        return False
    try:
        metadata = json.loads(metadata_json)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    if not isinstance(metadata, dict):
        return False
    if expected_origin and metadata.get("origin") != expected_origin:
        return False
    if expected_presentation_id and metadata.get("presentation_id") != expected_presentation_id:
        return False

    deliveries = metadata.get("deliveries")
    entries: list[Any]
    if isinstance(deliveries, list):
        entries = deliveries
    elif isinstance(deliveries, dict):
        entries = list(deliveries.values())
    else:
        return False

    for entry in entries:
        if isinstance(entry, str):
            status_val = entry.strip().lower()
            if status_val and status_val in target_statuses:
                return True
        elif isinstance(entry, dict):
            raw_status = entry.get("status")
            status_val = (
                str(raw_status).strip().lower()
                if isinstance(raw_status, str) and raw_status.strip()
                else "unknown"
            )
            if status_val in target_statuses:
                return True
    return False


_COLLECTIONS_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    json.JSONDecodeError,
    DatabaseError,
    StorageUnavailableError,
    InvalidStorageUserIdError,
)


def _count_row_total(row: Any) -> int:
    if not row:
        return 0
    if isinstance(row, dict):
        value = row.get("total")
    else:
        try:
            value = row["total"]
        except (IndexError, KeyError, TypeError):
            value = row[0]
    return int(value if value is not None else 0)


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _output_instant(value: object) -> datetime | None:
    """Read historical output timestamps as UTC, retaining supported ISO spellings."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("z"):
        text = text[:-1] + "Z"
    try:
        instant = parse_iso_utc(text)
        if instant is not None:
            return instant
        # Python 3.12 rejects ISO end-of-day while newer runtimes accept it.
        end = re.fullmatch(r"(.+[Tt ])24:?00(?::?00)?(?:[.,]0+)?(Z|[+-].+)?", text)
        if end is not None:
            midnight = parse_iso_utc(f"{end[1]}00:00:00{end[2] or ''}")
            if midnight is not None:
                return midnight + timedelta(days=1)
    except OverflowError:
        # A valid local year 1 or 9999 can fall outside the UTC datetime range.
        return None
    return None


def _extract_output_byte_size(metadata_json: str | None) -> int | None:
    if not metadata_json:
        return None
    try:
        payload = json.loads(metadata_json)
    except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
        return None
    if not isinstance(payload, dict):
        return None
    raw = payload.get("byte_size")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def _is_audiobook_output_type(type_value: str | None) -> bool:
    if not type_value:
        return False
    return str(type_value).startswith("audiobook_")


AUDIO_STUDIO_PROJECT_STATUSES = frozenset({"draft", "active", "archived", "error"})


def _validate_audio_studio_project_status(status: str | None) -> None:
    if status is not None and status not in AUDIO_STUDIO_PROJECT_STATUSES:
        raise ValueError("audio_studio_invalid_project_status")


def _resolve_output_size_bytes(user_id: str, storage_path: str | None) -> int | None:
    if not storage_path:
        return None
    try:
        user_int = int(user_id)
    except (TypeError, ValueError):
        logger.warning("audiobook_quota: invalid user id for output size: {}", user_id)
        return None
    try:
        outputs_dir = DatabasePaths.get_user_outputs_dir(user_int)
        return (outputs_dir / storage_path).stat().st_size
    except FileNotFoundError:
        logger.warning("audiobook_quota: missing output file {}", storage_path)
    except OSError as exc:
        logger.warning("audiobook_quota: failed to stat {}: {}", storage_path, exc)
    return None


def _settings_project_id(settings_json: str | None) -> str:
    """Use an empty string for examined settings without a usable legacy ID."""
    if not settings_json:
        return ""
    try:
        settings = json.loads(settings_json)
    except (TypeError, ValueError, RecursionError):
        return ""
    value = settings.get("project_id") if isinstance(settings, dict) else None
    if not isinstance(value, str) or "\x00" in value:
        return ""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return ""
    return value


def _project_alias_key(value: str) -> str:
    """Keep the lookup key within PostgreSQL index limits even for oversized historical values."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else ""


_AUDIOBOOK_PROJECT_DDL = """
CREATE TABLE IF NOT EXISTS audiobook_projects (
    id {key} PRIMARY KEY,
    user_id TEXT NOT NULL,
    project_id TEXT,
    project_id_checked_at TEXT,
    settings_project_key TEXT,
    title TEXT,
    source_ref TEXT,
    status TEXT,
    settings_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_audiobook_projects_user ON audiobook_projects(user_id);
"""

# Reuse the partial-index predicate verbatim in the pending-owner lookup.
_PENDING_AUDIOBOOK_PROJECT_ID = (
    "(project_id IS NULL OR project_id = '') AND settings_json IS NOT NULL AND settings_json <> '' "
    "AND (project_id_checked_at IS NULL OR project_id_checked_at <> updated_at)"
)

_SQLITE_PRAGMA_TABLES = {
    "audiobook_artifacts",
    "audiobook_chapters",
    "audiobook_projects",
    "collection_tags",
    "content_item_note_links",
    "content_item_tags",
    "content_items",
    "file_artifacts",
    "media_collection_items",
    "media_collection_runs",
    "media_collections",
    "notification_preferences",
    "notification_bridge_state",
    "output_templates",
    "outputs",
    "reminder_task_runs",
    "reminder_tasks",
    "saved_searches",
    "reading_digest_schedules",
    "reading_highlights",
    "user_notifications",
}


CONFERENCE_ITEM_STATUSES = {
    "planned",
    "processing",
    "completed",
    "skipped_existing",
    "submit_failed",
    "failed",
    "cancelled",
}


def _is_backfill_noop_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "duplicate column" in message or "already exists" in message


@dataclass
class OutputTemplateRow:
    id: int
    user_id: str
    name: str
    type: str
    format: str
    body: str
    description: str | None
    is_default: bool
    created_at: str
    updated_at: str
    metadata_json: str | None = None


@dataclass
class HighlightRow:
    id: int
    user_id: str
    item_id: int
    quote: str
    start_offset: int | None
    end_offset: int | None
    color: str | None
    note: str | None
    created_at: str
    anchor_strategy: str
    content_hash_ref: str | None
    context_before: str | None
    context_after: str | None
    state: str


@dataclass
class ReadingListHighlightRow(HighlightRow):
    item_title: str


@dataclass
class CollectionTagRow:
    id: int
    user_id: str
    name: str


@dataclass
class ContentItemRow:
    id: int
    user_id: str
    origin: str
    origin_type: str | None
    origin_id: int | None
    url: str | None
    canonical_url: str | None
    domain: str | None
    title: str | None
    summary: str | None
    notes: str | None
    content_hash: str | None
    word_count: int | None
    published_at: str | None
    status: str | None
    favorite: bool
    metadata_json: str | None
    media_id: int | None
    job_id: int | None
    run_id: int | None
    source_id: int | None
    read_at: str | None
    created_at: str
    updated_at: str
    tags: list[str]
    is_new: bool = False
    content_changed: bool = False
    uid: str = ""
    read_version: int = 0
    read_result: dict[str, Any] | None = None

    @property
    def is_read(self) -> bool:
        """Read state is independent of saved, reading or archived placement."""
        return self.read_at is not None


class AudiobookProjectOwnershipConflict(ValueError):
    """Historical projects with ambiguous delivery ownership must remain untouched."""


class QuickIngestPlanConflict(ValueError):
    """A stale source attempt or transport cannot change the current receipt."""


@dataclass
class MediaCollectionItemRow:
    id: int
    user_id: str
    collection_id: int
    ordinal: int
    source_url: str
    normalized_source_id: str | None
    source_kind: str | None
    title: str | None
    speaker: str | None
    published_at: str | None
    track: str | None
    duplicate_status: str
    status: str
    media_id: int | None
    content_item_id: int | None
    latest_job_id: str | None
    latest_run_id: int | None
    idempotency_key: str | None
    retry_count: int
    error_summary: str | None
    warnings: list[str]
    metadata: dict[str, Any]
    tags: list[str]
    created_at: str
    updated_at: str
    dispatch_state: str | None = None

    def require_plan_attempt_key(self) -> str:
        """Return the processing key required for every durable plan source."""
        if not self.idempotency_key:
            raise QuickIngestPlanConflict("The plan source is missing its processing key.")
        return self.idempotency_key


@dataclass
class MediaCollectionRow:
    id: int
    user_id: str
    name: str
    kind: str
    description: str | None
    source_url: str | None
    metadata: dict[str, Any]
    default_tags: list[str]
    deleted: bool
    created_at: str
    updated_at: str
    items: list[MediaCollectionItemRow]


@dataclass
class SavedSearchRow:
    id: int
    user_id: str
    name: str
    query_json: str
    sort: str | None
    created_at: str
    updated_at: str


@dataclass
class ContentItemNoteLinkRow:
    user_id: str
    item_id: int
    note_id: str
    created_at: str


@dataclass
class ReadingDigestScheduleRow:
    """Row model for reading_digest_schedules entries."""
    id: str
    tenant_id: str
    user_id: str
    name: str | None
    cron: str
    timezone: str | None
    enabled: bool
    require_online: bool
    filters_json: str
    template_id: int | None
    template_name: str | None
    format: str
    retention_days: int | None
    last_run_at: str | None
    next_run_at: str | None
    last_status: str | None
    created_at: str
    updated_at: str


@dataclass
class ReminderTaskRow:
    id: str
    user_id: str
    tenant_id: str
    title: str
    body: str | None
    link_type: str | None
    link_id: str | None
    link_url: str | None
    schedule_kind: str
    run_at: str | None
    cron: str | None
    timezone: str | None
    enabled: bool
    last_run_at: str | None
    next_run_at: str | None
    last_status: str | None
    created_at: str
    updated_at: str


@dataclass
class ReminderTaskRunRow:
    id: int
    task_id: str
    user_id: str
    scheduled_for: str | None
    job_id: str | None
    run_slot_utc: str
    run_slot_key: str
    status: str
    error: str | None
    created_at: str
    started_at: str | None
    completed_at: str | None


@dataclass
class UserNotificationRow:
    id: int
    user_id: str
    kind: str
    title: str
    message: str
    severity: str
    source_task_id: str | None
    source_task_run_id: int | None
    source_job_id: str | None
    source_domain: str | None
    source_job_type: str | None
    link_type: str | None
    link_id: str | None
    link_url: str | None
    dedupe_key: str | None
    retention_until: str | None
    archived_at: str | None
    created_at: str
    read_at: str | None
    dismissed_at: str | None
    snooze_task_id: str | None = None
    delivery_status: str = "pending"
    delivered_at: str | None = None


@dataclass
class NotificationPreferencesRow:
    user_id: str
    reminder_enabled: bool
    job_completed_enabled: bool
    job_failed_enabled: bool
    updated_at: str


@dataclass
class NotificationBridgeStateRow:
    consumer_name: str
    last_event_id: int
    lease_owner_id: str | None
    lease_expires_at: str | None
    updated_at: str


@dataclass
class VoiceProfileRow:
    profile_id: str
    user_id: str
    name: str
    default_voice: str
    default_speed: float
    chapter_overrides_json: str | None
    created_at: str
    updated_at: str


@dataclass
class AudiobookProjectRow:
    id: int
    user_id: str
    project_id: str | None
    title: str | None
    source_ref: str | None
    status: str | None
    settings_json: str | None
    created_at: str
    updated_at: str


@dataclass
class AudiobookChapterRow:
    id: int
    project_id: int
    chapter_index: int
    title: str | None
    start_offset: int | None
    end_offset: int | None
    voice_profile_id: str | None
    speed: float | None
    metadata_json: str | None


@dataclass
class AudiobookArtifactRow:
    id: int
    project_id: int
    artifact_type: str
    format: str
    output_id: int
    metadata_json: str | None


@dataclass
class AudioStudioProjectRow:
    id: int
    user_id: str
    project_id: str
    title: str
    workflow: str
    status: str
    settings_json: str
    current_revision_id: str | None
    created_at: str
    updated_at: str
    archived_at: str | None
    deleted: int
    deleted_at: str | None
    retention_until: str | None


@dataclass
class AudioStudioRevisionRow:
    revision_id: str
    project_row_id: int
    user_id: str
    parent_revision_id: str | None
    mutation_kind: str
    resource_kind: str
    resource_id: str
    content_hash: str
    payload_json: str
    created_at: str


@dataclass
class AudioStudioSectionRow:
    id: int
    project_row_id: int
    section_id: str
    workflow: str
    title: str | None
    body_text: str | None
    speaker_id: str | None
    order_index: int
    settings_json: str
    current_revision_id: str | None
    archived_at: str | None
    deleted: int
    deleted_at: str | None


@dataclass(frozen=True)
class AudioStudioSectionAudioHead:
    """Independent revision and Ready pointers for one saved section."""

    audio_state_version: int = 0
    edit_revision_id: str | None = None
    ready_artifact_id: str | None = None


@dataclass(frozen=True)
class AudioStudioSectionAudioSnapshot:
    """Owner-scoped section and audio pointers from one database read."""

    project: AudioStudioProjectRow
    section_id: str
    head: AudioStudioSectionAudioHead


@dataclass(frozen=True)
class AudioStudioStoredSectionEdit:
    """Current section pointer, immutable revision, and optional original receipt."""

    section: AudioStudioSectionAudioSnapshot
    revision: AudioStudioRevisionRow | None
    receipt: AudioStudioIdempotencyRecordRow | None


@dataclass(frozen=True)
class AudioStudioSectionStageRow:
    """One durable upload intent and its original quota identity."""

    stage_id: str
    project_row_id: int
    section_id: str
    user_id: str
    user_uuid: str
    request_key: str
    byte_length: int
    sha256: str
    derived_from_json: str | None
    expires_at: str
    state: str
    wav_info_json: str | None
    artifact_id: str | None


@dataclass(frozen=True)
class AudioStudioReadyExportAttemptRow:
    """Durable file and quota ownership for one worker attempt."""

    attempt_id: str
    project_row_id: int
    user_id: str
    user_uuid: str
    job_uuid: str
    expires_at: str
    state: str


@dataclass(frozen=True)
class AudioStudioSectionAudioPurge:
    """Owned pilot allocations eligible for archived project removal."""

    artifacts: int
    stages: list[AudioStudioSectionStageRow]
    exports: list[AudioStudioReadyExportAttemptRow]


class AudioStudioSectionAudioPurged(ValueError):
    """The archived project's section-editing state was retired by an operator."""

    def __init__(self) -> None:
        super().__init__("section_audio_purged")


@dataclass
class AudioStudioTrackRow:
    id: int
    project_row_id: int
    track_id: str
    name: str
    kind: str
    order_index: int
    muted: int
    solo: int
    volume: float
    settings_json: str
    current_revision_id: str | None
    archived_at: str | None
    deleted: int
    deleted_at: str | None


@dataclass
class AudioStudioClipRow:
    id: int
    project_row_id: int
    clip_id: str
    section_id: str | None
    track_id: str
    title: str | None
    clip_type: str
    start_ms: int
    duration_ms: int | None
    volume: float
    fade_in_ms: int
    fade_out_ms: int
    muted: int
    artifact_id: str | None
    settings_json: str
    current_revision_id: str | None
    archived_at: str | None
    deleted: int
    deleted_at: str | None


@dataclass
class AudioStudioArtifactRow:
    id: int
    project_row_id: int
    artifact_id: str
    artifact_type: str
    provider: str | None
    output_id: int | None
    storage_path: str | None
    mime_type: str | None
    size_bytes: int | None
    source_resource_kind: str | None
    source_resource_id: str | None
    source_revision_id: str | None
    content_hash: str
    metadata_json: str
    created_at: str
    archived_at: str | None
    deleted: int
    deleted_at: str | None


@dataclass(frozen=True)
class AudioStudioReadySection:
    """A live section, its audio state and the eligible selected artifact if present."""

    section: AudioStudioSectionRow
    head: AudioStudioSectionAudioHead
    ready: AudioStudioArtifactRow | None


def require_audio_studio_section_source(artifact: AudioStudioArtifactRow, section_id: str) -> None:
    """Require a generated take or committed edit source from this exact section."""
    if (
        artifact.artifact_type not in {"generated_audio", "section_audio_source"}
        or artifact.source_resource_kind != "section"
        or artifact.source_resource_id != section_id
    ):
        raise KeyError("section_audio_source_not_found")


def _is_ready_audio_metadata(artifact: AudioStudioArtifactRow) -> bool:
    """Check indexed WAV identity without opening a file inside a database transaction."""
    if artifact.artifact_type == "generated_audio":
        # ACE-Step only generates music, including artifacts that predate generation_kind.
        if artifact.provider == "ace_step":
            return False
        try:
            metadata = json.loads(artifact.metadata_json or "{}")
        except (TypeError, ValueError):
            metadata = {}
        if isinstance(metadata, dict) and metadata.get("generation_kind") == "music":
            return False
    return bool(
        artifact.artifact_type in {"generated_audio", "section_audio_mix"}
        and artifact.source_resource_kind == "section"
        and artifact.archived_at is None
        and (artifact.mime_type or "").partition(";")[0].strip().lower()
        in {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}
        and artifact.size_bytes is not None
        and artifact.size_bytes >= 44
        and artifact.storage_path
        and len(artifact.content_hash or "") == 64
        and all(char in "0123456789abcdef" for char in artifact.content_hash.lower())
    )


@dataclass
class AudioStudioGenerationJobRow:
    id: int
    project_row_id: int
    job_id: str
    provider: str
    operation: str
    target_resource_kind: str
    target_resource_id: str
    target_revision_id: str
    idempotency_key: str | None
    status: str
    request_json: str
    result_json: str | None
    created_at: str
    updated_at: str


@dataclass
class AudioStudioIdempotencyRecordRow:
    namespace: str
    key: str
    user_id: str
    project_row_id: int | None
    request_hash: str
    response_json: str
    created_at: str
    updated_at: str


_PrepareSectionManifest = Callable[
    [
        Callable[[str], AudioStudioSectionStageRow],
        Callable[[str], AudioStudioArtifactRow],
        Callable[[str, str | None], AudioStudioArtifactRow],
        str,
    ],
    tuple[dict[str, Any], dict[str, str], dict[str, Any], int],
]


def _pin_collections_public_operation(method):
    @functools.wraps(method)
    def wrapper(self: CollectionsDatabase, *args: Any, **kwargs: Any):
        with self._operation_backend_pin():
            return method(self, *args, **kwargs)

    return wrapper


def _decorate_collections_public_operations(cls: type[CollectionsDatabase]) -> type[CollectionsDatabase]:
    for name, attribute in list(vars(cls).items()):
        if name.startswith("_") or name in {"ensure_schema", "transaction", "notification_snooze_snapshot", "reminder_transaction"}:
            continue
        if isinstance(attribute, (classmethod, staticmethod, property, type)):
            continue
        if not callable(attribute):
            continue
        setattr(cls, name, _pin_collections_public_operation(attribute))
    return cls


# Spans the whole of ensure_schema(): the first table it creates through the
# last, so a partially built database fails verification.
_COLLECTIONS_REQUIRED_TABLES = (
    "personal_collections",
    "personal_collection_versions",
    "personal_collection_creations",
    "personal_collection_devices",
    "personal_collection_receipts",
    "reading_content_devices",
    "reading_content_items",
    "reading_content_receipts",
    "reading_bookmark_store",
    "reading_bookmark_devices",
    "reading_bookmark_items",
    "reading_bookmark_receipts",
    "reading_import_receipts",
    "output_templates",
    "outputs",
    "reminder_tasks",
    "file_artifacts",
    "file_artifact_export_cleanup",
    "file_export_handoffs",
    "audio_studio_idempotency_keys",
    "audio_studio_section_audio",
    "audio_studio_section_audio_stages",
    "audio_studio_section_source_pins",
    "audio_studio_ready_export_attempts",
    "quick_ingest_plans",
    "quick_ingest_plan_sources",
    "quick_ingest_plan_attempts",
)

# A partially linked or duplicate snooze still belongs to the earliest linked
# notification. Apply dismissal, paging and archive-page filters only afterwards.
_ACTIVE_SNOOZE_OWNERS = """
    FROM reminder_tasks AS t
    LEFT JOIN user_notifications AS n ON n.user_id = t.user_id
        AND n.snooze_task_id = t.id
        AND n.id = (
            SELECT MIN(owner.id) FROM user_notifications AS owner
            WHERE owner.user_id = t.user_id AND owner.snooze_task_id = t.id
        )
    WHERE t.user_id = ? AND t.enabled = ? AND t.schedule_kind = 'one_time' AND t.run_at <> ''
"""
_UNLINKED_SNOOZE = " AND n.id IS NULL AND substr(t.title, 1, ?) = ?"


_POSTGRES_COLLECTIONS_AUTHORITY_SQL = (
    "SELECT CASE WHEN to_regclass('public.output_templates') IS NULL "
    "THEN has_schema_privilege(current_user,'public','CREATE') "
    "ELSE pg_has_role(current_user,(SELECT relowner FROM pg_class "
    "WHERE oid=to_regclass('public.output_templates')),'USAGE') END AS can_migrate, "
    "to_regclass('public.idx_audiobook_projects_pending_id') IS NOT NULL "
    "AND to_regclass('public.idx_audiobook_settings_id') IS NOT NULL "
    "AND to_regclass('public.personal_collections') IS NOT NULL "
    "AND to_regclass('public.personal_collection_versions') IS NOT NULL "
    "AND to_regclass('public.personal_collection_creations') IS NOT NULL "
    "AND to_regclass('public.personal_collection_devices') IS NOT NULL "
    "AND to_regclass('public.personal_collection_receipts') IS NOT NULL AS schema_current"
)

# These indexes also mark the completed historical column upgrades on an in-place SQLite restore.
_COLLECTIONS_MIGRATED_INDEXES = {
    "idx_file_artifacts_export_status": ("file_artifacts", "export_status"),
    "idx_file_artifacts_retention_until": ("file_artifacts", "retention_until"),
    "idx_file_artifacts_deleted_at": ("file_artifacts", "deleted_at"),
    "idx_file_artifacts_export_expires_at": ("file_artifacts", "export_expires_at"),
    "idx_content_items_job": ("content_items", "job_id"),
    "idx_content_items_run": ("content_items", "run_id"),
}


# Required readable columns and uniqueness after canonical owner backfills.
_POSTGRES_COLLECTIONS_SCHEMA = {
    "personal_collections": ("scan_id user_id id revision record_json record_bytes", "scan_id"),
    "personal_collection_versions": ("user_id id owner_epoch revision head", "user_id id owner_epoch revision"),
    "personal_collection_creations": ("user_id id request_hash", "user_id id"),
    "personal_collection_devices": ("user_id dataset_id device_id", "user_id dataset_id device_id"),
    "personal_collection_receipts": (
        "user_id dataset_id device_id mutation_id request_hash accepted_head", "user_id dataset_id device_id mutation_id"
    ),
    "reading_content_devices": ("user_id dataset_id device_id", "user_id dataset_id device_id"),
    "reading_content_items": (
        "scan_id user_id dataset_id portable_id kind native_key parent_id record_json native_hash pending revision",
        "scan_id",
    ),
    "reading_content_receipts": (
        "user_id dataset_id device_id mutation_id request_hash accepted_head", "user_id dataset_id device_id mutation_id"
    ),
    "reading_bookmark_store": ("singleton generation", "singleton"),
    "reading_bookmark_devices": ("user_id dataset_id device_id", "user_id dataset_id device_id"),
    "reading_bookmark_items": ("scan_id user_id portable_id native_id revision", "scan_id"),
    "reading_bookmark_receipts": (
        "user_id dataset_id device_id mutation_id request_hash accepted_head", "user_id dataset_id device_id mutation_id"
    ),
    "watchlist_output_versions": ("user_id run_id last_version", "user_id run_id"),
    "file_export_handoffs": ("generation user_id request_key request_digest file_id settings_json published retired", "generation"),
    "reading_import_receipts": ("user_id job_uuid result_json", "user_id job_uuid"),
    "output_templates": (
        "id user_id name type format body description is_default created_at updated_at metadata_json",
        "id",
    ),
    "reading_highlights": (
        "id user_id item_id quote start_offset end_offset color note created_at "
        "anchor_strategy content_hash_ref context_before context_after state",
        "id",
    ),
    "outputs": (
        "id user_id job_id run_id type title format storage_path metadata_json workspace_tag created_at "
        "media_item_id chatbook_path idempotency_key deleted deleted_at retention_until purge_state purge_keep_identity",
        "id",
    ),
    "removed_presentation_renders": ("user_id render_key file_token", "user_id render_key"),
    "reading_digest_schedules": (
        "id tenant_id user_id name cron timezone enabled require_online filters_json "
        "template_id template_name format retention_days last_run_at next_run_at "
        "last_status created_at updated_at",
        "id",
    ),
    "reminder_tasks": (
        "id user_id tenant_id title body link_type link_id link_url schedule_kind run_at cron "
        "timezone enabled last_run_at next_run_at last_status created_at updated_at",
        "id",
    ),
    "reminder_task_runs": (
        "id task_id user_id scheduled_for job_id run_slot_utc run_slot_key status error "
        "created_at started_at completed_at",
        "id",
    ),
    "user_notifications": (
        "id user_id kind title message severity source_task_id source_task_run_id "
        "source_job_id source_domain source_job_type link_type link_id link_url dedupe_key "
        "retention_until archived_at created_at read_at dismissed_at snooze_task_id "
        "delivery_status delivered_at",
        "id",
    ),
    "notification_preferences": (
        "user_id reminder_enabled job_completed_enabled job_failed_enabled updated_at",
        "user_id",
    ),
    "notification_bridge_state": (
        "consumer_name last_event_id lease_owner_id lease_expires_at updated_at",
        "consumer_name",
    ),
    "file_artifact_export_cleanup": (
        "user_id storage_path file_id generation expected_expires_at due_at",
        "user_id storage_path",
    ),
    "file_artifacts": (
        "id user_id file_type title structured_json validation_json export_status export_format "
        "export_storage_path export_bytes export_content_type export_job_id export_expires_at "
        "export_consumed_at export_generation metadata_json created_at updated_at deleted deleted_at retention_until",
        "id",
    ),
    "audiobook_projects": (
        "id user_id project_id project_id_checked_at settings_project_key title source_ref status settings_json created_at updated_at", "id"
    ),
    "audiobook_chapters": (
        "id project_id chapter_index title start_offset end_offset voice_profile_id speed metadata_json",
        "id",
    ),
    "audiobook_artifacts": ("id project_id artifact_type format output_id metadata_json", "id"),
    "audiobook_voice_profiles": (
        "profile_id user_id name default_voice default_speed chapter_overrides_json created_at updated_at",
        "profile_id",
    ),
    "audiobook_output_usage": ("user_id used_bytes updated_at", "user_id"),
    "audio_studio_projects": (
        "id user_id project_id title workflow status settings_json current_revision_id "
        "created_at updated_at archived_at deleted deleted_at retention_until",
        "id",
    ),
    "audio_studio_project_revisions": (
        "id revision_id project_row_id user_id parent_revision_id mutation_kind "
        "resource_kind resource_id content_hash payload_json created_at",
        "id",
    ),
    "audio_studio_sections": (
        "id project_row_id section_id workflow title body_text speaker_id order_index "
        "settings_json current_revision_id archived_at deleted deleted_at",
        "id",
    ),
    "audio_studio_section_audio": (
        "project_row_id section_id user_id audio_state_version edit_revision_id ready_artifact_id",
        "project_row_id section_id",
    ),
    "audio_studio_section_audio_stages": (
        "stage_id project_row_id section_id user_id user_uuid request_key byte_length sha256 "
        "derived_from_json expires_at state wav_info_json artifact_id",
        "stage_id",
    ),
    "audio_studio_section_source_pins": ("project_row_id artifact_id user_id", "project_row_id artifact_id"),
    "audio_studio_ready_export_attempts": (
        "attempt_id project_row_id user_id user_uuid job_uuid expires_at state",
        "attempt_id",
    ),
    "audio_studio_tracks": (
        "id project_row_id track_id name kind order_index muted solo volume settings_json "
        "current_revision_id archived_at deleted deleted_at",
        "id",
    ),
    "audio_studio_clips": (
        "id project_row_id clip_id section_id track_id title clip_type start_ms duration_ms "
        "volume fade_in_ms fade_out_ms muted artifact_id settings_json current_revision_id "
        "archived_at deleted deleted_at",
        "id",
    ),
    "audio_studio_artifacts": (
        "id project_row_id artifact_id artifact_type provider output_id storage_path "
        "mime_type size_bytes source_resource_kind source_resource_id source_revision_id "
        "content_hash metadata_json created_at archived_at deleted deleted_at",
        "id",
    ),
    "audio_studio_generation_jobs": (
        "id project_row_id job_id provider operation target_resource_kind "
        "target_resource_id target_revision_id idempotency_key status request_json "
        "result_json created_at updated_at",
        "id",
    ),
    "audio_studio_idempotency_keys": (
        "namespace key user_id project_row_id request_hash response_json created_at updated_at",
        "namespace key user_id",
    ),
    "collection_tags": ("id user_id name", "id"),
    "content_items": (
        "id user_id origin origin_type origin_id url canonical_url domain title summary notes "
        "content_hash word_count published_at status favorite metadata_json media_id job_id run_id "
        "source_id read_at created_at updated_at",
        "id",
    ),
    "quick_ingest_plan_attempts": ("user_id attempt_key item_id retry_count", "user_id attempt_key"),
    "quick_ingest_plans": ("user_id plan_key collection_id", "user_id plan_key"),
    "quick_ingest_plan_sources": (
        "user_id plan_key source_key item_id claimed_attempt attempt_key dispatch_state",
        "user_id plan_key source_key",
    ),
    "media_collections": (
        "id user_id name kind description source_url metadata_json default_tags_json deleted created_at updated_at",
        "id",
    ),
    "media_collection_items": (
        "id user_id collection_id ordinal source_url normalized_source_id source_kind "
        "title speaker published_at track duplicate_status status media_id content_item_id "
        "latest_job_id latest_run_id idempotency_key retry_count error_summary "
        "warnings_json metadata_json tags_json created_at updated_at",
        "id",
    ),
    "media_collection_runs": (
        "id user_id collection_id batch_id status requested_count queued_count "
        "processing_count completed_count failed_count skipped_count cancelled_count "
        "options_json summary_json started_at completed_at created_at updated_at",
        "id",
    ),
    "content_item_tags": ("item_id tag_id", ""),
    "saved_searches": ("id user_id name query_json sort created_at updated_at", "id"),
    "content_item_note_links": ("user_id item_id note_id created_at", "user_id item_id note_id"),
}
_POSTGRES_COLLECTIONS_UNIQUE_KEYS = {
    "audio_studio_section_audio_stages": ("user_id project_row_id section_id request_key",),
    "personal_collections": ["user_id id"],
    "reading_content_items": ["user_id dataset_id portable_id", "user_id dataset_id kind native_key"],
    "reading_bookmark_items": ["user_id portable_id", "user_id native_id"],
    "file_export_handoffs": ["user_id request_key", "file_id"],
    "quick_ingest_plan_attempts": ["user_id item_id retry_count"],
    "quick_ingest_plan_sources": ["user_id item_id"],
    "collection_tags": ["user_id name"],
    "content_item_tags": ["item_id tag_id"],
}
_POSTGRES_COLLECTIONS_UNIQUE_INDEXES = {
    "ux_output_templates_user_name": ("output_templates", "user_id name", None),
    "ux_reminder_task_runs_slot": ("reminder_task_runs", "task_id run_slot_key", None),
    "ux_user_notifications_user_dedupe": ("user_notifications", "user_id dedupe_key", "dedupe_key IS NOT NULL"),
    "ux_audiobook_chapters_project_index": ("audiobook_chapters", "project_id chapter_index", None),
    "ux_audio_studio_projects_user_project_id": ("audio_studio_projects", "user_id project_id", None),
    "ux_audio_studio_revisions_user_revision_id": ("audio_studio_project_revisions", "user_id revision_id", None),
    "ux_audio_studio_sections_project_section": ("audio_studio_sections", "project_row_id section_id", None),
    "ux_audio_studio_tracks_project_track": ("audio_studio_tracks", "project_row_id track_id", None),
    "ux_audio_studio_clips_project_clip": ("audio_studio_clips", "project_row_id clip_id", None),
    "ux_audio_studio_artifacts_project_artifact": ("audio_studio_artifacts", "project_row_id artifact_id", None),
    "ux_audio_studio_generation_jobs_project_job": ("audio_studio_generation_jobs", "project_row_id job_id", None),
    "ux_content_items_user_canonical": ("content_items", "user_id canonical_url", "canonical_url IS NOT NULL"),
    "ux_content_items_user_hash": ("content_items", "user_id content_hash", "content_hash IS NOT NULL"),
    "ux_media_collection_items_collection_ordinal": ("media_collection_items", "user_id collection_id ordinal", None),
    "ux_saved_searches_user_name": ("saved_searches", "user_id name", None),
    "ux_outputs_user_idempotency_active": (
        "outputs",
        "user_id idempotency_key",
        "idempotency_key IS NOT NULL AND deleted = FALSE",
    ),
    "ux_outputs_user_title_format": ("outputs", "user_id title format", "deleted = FALSE"),
}



def _postgres_predicate_matches(actual: str | None, expected: str | None) -> bool:
    """Ignore redundant parentheses while preserving the expression's operator tree."""
    if actual is None or expected is None:
        return actual is expected

    def undecorate(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Paren):
            return node.this.transform(undecorate, copy=False)
        return node

    try:
        return parse_one(actual, read="postgres").transform(undecorate) == parse_one(
            expected, read="postgres"
        ).transform(undecorate)
    except (ParseError, ValueError, TypeError):
        return False



def _validate_postgres_plan_policies(backend: DatabaseBackend, connection: Any = None) -> None:
    """Require one enforced owner policy per ledger, including its write predicate."""
    for tables, policy in ((QUICK_INGEST_PLAN_TABLES, "quick_ingest_owner"), (COLLECTIONS_OWNER_TABLES, "collections_owner")):
        rows = backend.execute(
            f"""
            SELECT c.relname, c.relrowsecurity AND c.relforcerowsecurity AS enforced,
                   p.polname, p.polcmd, p.polpermissive, p.polroles = ARRAY[0::oid] AS public_role,
                   pg_get_expr(p.polqual, c.oid) AS read_predicate,
                   pg_get_expr(p.polwithcheck, c.oid) AS write_predicate
            FROM pg_catalog.pg_class c JOIN pg_catalog.pg_policy p ON p.polrelid = c.oid
            WHERE c.relnamespace = 'public'::regnamespace AND c.relname IN ({",".join("?" * len(tables))})
            """,  # nosec B608 -- placeholders only.
            tables,
            connection=connection,
        ).rows
        protected = {
            row["relname"] for row in rows
            if row["enforced"] and row["polname"] == policy and row["polcmd"] == "*"
            and row["polpermissive"] and row["public_role"]
            and _postgres_predicate_matches(row["read_predicate"], COLLECTIONS_LEDGER_OWNER)
            and _postgres_predicate_matches(row["write_predicate"], COLLECTIONS_LEDGER_OWNER)
        }
        if len(rows) != len(tables) or protected != set(tables):
            raise DatabaseError(f"Collections PostgreSQL {policy} policies require owner migration")


def _validate_file_export_access(backend: DatabaseBackend, connection: Any = None) -> None:
    """Admit owner DML and only the migration role's read-only worker projection."""
    policies = backend.execute(
        """
        SELECT p.polname, p.polcmd, p.polpermissive, p.polroles = ARRAY[0::oid] AS public_role,
               p.polroles = ARRAY[f.proowner] AS definer_only,
               pg_get_expr(p.polqual, t.oid) AS read_predicate,
               pg_get_expr(p.polwithcheck, t.oid) AS write_predicate
        FROM pg_catalog.pg_class t JOIN pg_catalog.pg_policy p ON p.polrelid = t.oid
        JOIN pg_catalog.pg_proc f ON f.oid = to_regprocedure('public.file_export_pending_owners()')
        WHERE t.oid = to_regclass('public.file_export_handoffs')
          AND t.relrowsecurity AND t.relforcerowsecurity
          AND f.prosecdef AND f.proretset AND f.prorettype = 'text'::regtype AND f.provolatile = 's'
          AND f.prolang = (SELECT oid FROM pg_catalog.pg_language WHERE lanname='sql') AND f.prosrc = ?
          AND f.proconfig = ARRAY['search_path=pg_catalog, pg_temp', 'application_name=tldw_file_export_discovery']
          AND pg_has_role(f.proowner, t.relowner, 'USAGE')
          AND NOT EXISTS (SELECT 1 FROM aclexplode(COALESCE(f.proacl, acldefault('f',f.proowner)))
                          WHERE grantee = 0 AND privilege_type = 'EXECUTE')
          AND NOT EXISTS (SELECT 1 FROM unnest(ARRAY['SELECT','INSERT','UPDATE','DELETE']) privilege
                          WHERE NOT has_table_privilege(current_user, t.oid, privilege))
        """,
        (FILE_EXPORT_OWNER_QUERY,),
        connection=connection,
    ).rows
    by_name = {row["polname"]: row for row in policies}
    owner, discovery = by_name.get("file_export_owner"), by_name.get("file_export_discovery")
    if not (
        len(policies) == 2 and owner and discovery
        and owner["polcmd"] == "*" and owner["public_role"] and owner["polpermissive"]
        and _postgres_predicate_matches(owner["read_predicate"], COLLECTIONS_LEDGER_OWNER)
        and _postgres_predicate_matches(owner["write_predicate"], COLLECTIONS_LEDGER_OWNER)
        and discovery["polcmd"] == "r" and discovery["definer_only"] and discovery["polpermissive"]
        and _postgres_predicate_matches(discovery["read_predicate"], FILE_EXPORT_DISCOVERY_PREDICATE)
    ):
        raise DatabaseError("Collections PostgreSQL file export access requires owner migration")


READING_IMPORT_RECEIPT_DDL = """
CREATE TABLE IF NOT EXISTS reading_import_receipts (
    user_id TEXT NOT NULL,
    job_uuid TEXT NOT NULL,
    result_json TEXT,
    PRIMARY KEY (user_id, job_uuid)
);
"""


QUICK_INGEST_PLAN_DDL = """
CREATE TABLE IF NOT EXISTS quick_ingest_plans (
    user_id TEXT NOT NULL,
    plan_key TEXT NOT NULL,
    collection_id BIGINT REFERENCES media_collections(id),
    PRIMARY KEY (user_id, plan_key)
);
CREATE TABLE IF NOT EXISTS quick_ingest_plan_sources (
    user_id TEXT NOT NULL,
    plan_key TEXT NOT NULL,
    source_key TEXT NOT NULL,
    item_id BIGINT NOT NULL REFERENCES media_collection_items(id),
    claimed_attempt INTEGER NOT NULL DEFAULT -1,
    attempt_key TEXT NOT NULL,
    dispatch_state TEXT NOT NULL DEFAULT 'unclaimed'
        CHECK(dispatch_state IN ('unclaimed','reserved','jobs','web','fallback_ready','add','settled')),
    PRIMARY KEY (user_id, plan_key, source_key),
    UNIQUE (user_id, item_id),
    FOREIGN KEY (user_id, plan_key) REFERENCES quick_ingest_plans(user_id, plan_key)
);
CREATE TABLE IF NOT EXISTS quick_ingest_plan_attempts (
    user_id TEXT NOT NULL,
    attempt_key TEXT NOT NULL,
    item_id BIGINT NOT NULL,
    retry_count INTEGER NOT NULL CHECK(retry_count >= 0),
    PRIMARY KEY(user_id, attempt_key),
    UNIQUE(user_id, item_id, retry_count),
    FOREIGN KEY(user_id, item_id) REFERENCES quick_ingest_plan_sources(user_id, item_id)
);
"""

POSTGRES_CONTENT_DDL = """
            CREATE TABLE IF NOT EXISTS collection_tags (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                UNIQUE (user_id, name)
            );

            CREATE TABLE IF NOT EXISTS content_items (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                origin TEXT NOT NULL,
                origin_type TEXT,
                origin_id BIGINT,
                url TEXT,
                canonical_url TEXT,
                domain TEXT,
                title TEXT,
                summary TEXT,
                notes TEXT,
                content_hash TEXT,
                word_count INTEGER,
                published_at TEXT,
                status TEXT,
                favorite INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT,
                media_id BIGINT,
                job_id BIGINT,
                run_id BIGINT,
                source_id BIGINT,
                read_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS ux_content_items_user_canonical ON content_items(user_id, canonical_url) WHERE canonical_url IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS ux_content_items_user_hash ON content_items(user_id, content_hash) WHERE content_hash IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_content_items_user_updated ON content_items(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_content_items_user_domain ON content_items(user_id, domain);

            CREATE TABLE IF NOT EXISTS media_collections (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                description TEXT,
                source_url TEXT,
                metadata_json TEXT,
                default_tags_json TEXT,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_media_collections_user_updated
                ON media_collections(user_id, deleted, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_media_collections_user_kind
                ON media_collections(user_id, kind, deleted, updated_at DESC);

            CREATE TABLE IF NOT EXISTS media_collection_items (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                collection_id BIGINT NOT NULL,
                ordinal INTEGER NOT NULL,
                source_url TEXT NOT NULL,
                normalized_source_id TEXT,
                source_kind TEXT,
                title TEXT,
                speaker TEXT,
                published_at TEXT,
                track TEXT,
                duplicate_status TEXT NOT NULL DEFAULT 'unknown',
                status TEXT NOT NULL DEFAULT 'planned',
                media_id BIGINT,
                content_item_id BIGINT,
                latest_job_id TEXT,
                latest_run_id BIGINT,
                idempotency_key TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0,
                error_summary TEXT,
                warnings_json TEXT,
                metadata_json TEXT,
                tags_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_collection
                ON media_collection_items(user_id, collection_id, ordinal);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_media_collection_items_collection_ordinal
                ON media_collection_items(user_id, collection_id, ordinal);
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_source
                ON media_collection_items(user_id, normalized_source_id);
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_media
                ON media_collection_items(user_id, media_id);
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_job
                ON media_collection_items(user_id, latest_job_id);

            CREATE TABLE IF NOT EXISTS media_collection_runs (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                collection_id BIGINT NOT NULL,
                batch_id TEXT,
                status TEXT NOT NULL,
                requested_count INTEGER NOT NULL DEFAULT 0,
                queued_count INTEGER NOT NULL DEFAULT 0,
                processing_count INTEGER NOT NULL DEFAULT 0,
                completed_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                skipped_count INTEGER NOT NULL DEFAULT 0,
                cancelled_count INTEGER NOT NULL DEFAULT 0,
                options_json TEXT,
                summary_json TEXT,
                started_at TEXT,
                completed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_media_collection_runs_collection
                ON media_collection_runs(user_id, collection_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_media_collection_runs_batch
                ON media_collection_runs(user_id, batch_id);

            CREATE TABLE IF NOT EXISTS content_item_tags (
                item_id BIGINT NOT NULL,
                tag_id BIGINT NOT NULL,
                UNIQUE (item_id, tag_id)
            );

            CREATE TABLE IF NOT EXISTS saved_searches (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                query_json TEXT NOT NULL,
                sort TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_saved_searches_user_name ON saved_searches(user_id, name);
            CREATE INDEX IF NOT EXISTS idx_saved_searches_user_updated ON saved_searches(user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS content_item_note_links (
                user_id TEXT NOT NULL,
                item_id BIGINT NOT NULL,
                note_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, item_id, note_id)
            );
            CREATE INDEX IF NOT EXISTS idx_content_item_note_links_user_item
                ON content_item_note_links(user_id, item_id, created_at DESC);
            """


SQLITE_CONTENT_DDL = """
            CREATE TABLE IF NOT EXISTS collection_tags (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                UNIQUE (user_id, name)
            );

            CREATE TABLE IF NOT EXISTS content_items (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                origin TEXT NOT NULL,
                origin_type TEXT,
                origin_id INTEGER,
                url TEXT,
                canonical_url TEXT,
                domain TEXT,
                title TEXT,
                summary TEXT,
                notes TEXT,
                content_hash TEXT,
                word_count INTEGER,
                published_at TEXT,
                status TEXT,
                favorite INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT,
                media_id INTEGER,
                job_id INTEGER,
                run_id INTEGER,
                source_id INTEGER,
                read_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS ux_content_items_user_canonical ON content_items(user_id, canonical_url) WHERE canonical_url IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS ux_content_items_user_hash ON content_items(user_id, content_hash) WHERE content_hash IS NOT NULL;
            CREATE INDEX IF NOT EXISTS idx_content_items_user_updated ON content_items(user_id, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_content_items_user_domain ON content_items(user_id, domain);

            CREATE TABLE IF NOT EXISTS media_collections (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                description TEXT,
                source_url TEXT,
                metadata_json TEXT,
                default_tags_json TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_media_collections_user_updated
                ON media_collections(user_id, deleted, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_media_collections_user_kind
                ON media_collections(user_id, kind, deleted, updated_at DESC);

            CREATE TABLE IF NOT EXISTS media_collection_items (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                collection_id INTEGER NOT NULL,
                ordinal INTEGER NOT NULL,
                source_url TEXT NOT NULL,
                normalized_source_id TEXT,
                source_kind TEXT,
                title TEXT,
                speaker TEXT,
                published_at TEXT,
                track TEXT,
                duplicate_status TEXT NOT NULL DEFAULT 'unknown',
                status TEXT NOT NULL DEFAULT 'planned',
                media_id INTEGER,
                content_item_id INTEGER,
                latest_job_id TEXT,
                latest_run_id INTEGER,
                idempotency_key TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0,
                error_summary TEXT,
                warnings_json TEXT,
                metadata_json TEXT,
                tags_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_collection
                ON media_collection_items(user_id, collection_id, ordinal);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_media_collection_items_collection_ordinal
                ON media_collection_items(user_id, collection_id, ordinal);
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_source
                ON media_collection_items(user_id, normalized_source_id);
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_media
                ON media_collection_items(user_id, media_id);
            CREATE INDEX IF NOT EXISTS idx_media_collection_items_job
                ON media_collection_items(user_id, latest_job_id);

            CREATE TABLE IF NOT EXISTS media_collection_runs (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                collection_id INTEGER NOT NULL,
                batch_id TEXT,
                status TEXT NOT NULL,
                requested_count INTEGER NOT NULL DEFAULT 0,
                queued_count INTEGER NOT NULL DEFAULT 0,
                processing_count INTEGER NOT NULL DEFAULT 0,
                completed_count INTEGER NOT NULL DEFAULT 0,
                failed_count INTEGER NOT NULL DEFAULT 0,
                skipped_count INTEGER NOT NULL DEFAULT 0,
                cancelled_count INTEGER NOT NULL DEFAULT 0,
                options_json TEXT,
                summary_json TEXT,
                started_at TEXT,
                completed_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_media_collection_runs_collection
                ON media_collection_runs(user_id, collection_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_media_collection_runs_batch
                ON media_collection_runs(user_id, batch_id);

            CREATE TABLE IF NOT EXISTS content_item_tags (
                item_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL,
                UNIQUE (item_id, tag_id)
            );

            CREATE TABLE IF NOT EXISTS saved_searches (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                query_json TEXT NOT NULL,
                sort TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (user_id, name)
            );
            CREATE INDEX IF NOT EXISTS idx_saved_searches_user_updated ON saved_searches(user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS content_item_note_links (
                user_id TEXT NOT NULL,
                item_id INTEGER NOT NULL,
                note_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (user_id, item_id, note_id)
            );
            CREATE INDEX IF NOT EXISTS idx_content_item_note_links_user_item
                ON content_item_note_links(user_id, item_id, created_at DESC);
            """


_SECTION_AUDIO_DDL = """
    CREATE TABLE IF NOT EXISTS audio_studio_section_audio (
        project_row_id BIGINT NOT NULL,
        section_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        audio_state_version BIGINT NOT NULL DEFAULT 0 CHECK (audio_state_version >= 0),
        edit_revision_id TEXT,
        ready_artifact_id TEXT,
        PRIMARY KEY (project_row_id, section_id),
        FOREIGN KEY (project_row_id, section_id)
            REFERENCES audio_studio_sections (project_row_id, section_id) ON DELETE CASCADE
    );
    CREATE INDEX IF NOT EXISTS idx_audio_studio_section_audio_owner
        ON audio_studio_section_audio (user_id, project_row_id);
    CREATE TABLE IF NOT EXISTS audio_studio_section_audio_stages (
        stage_id TEXT PRIMARY KEY NOT NULL,
        project_row_id BIGINT NOT NULL,
        section_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        user_uuid TEXT NOT NULL,
        request_key TEXT NOT NULL,
        byte_length BIGINT NOT NULL CHECK (byte_length > 0),
        sha256 TEXT NOT NULL,
        derived_from_json TEXT,
        expires_at TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('pending','reserved','uploaded','promoted','retired','expired')),
        wav_info_json TEXT,
        artifact_id TEXT,
        UNIQUE (user_id, project_row_id, section_id, request_key),
        FOREIGN KEY (project_row_id, section_id)
            REFERENCES audio_studio_sections (project_row_id, section_id)
    );
    CREATE INDEX IF NOT EXISTS idx_audio_studio_stages_expiry
        ON audio_studio_section_audio_stages (user_id, state, expires_at);
    CREATE TABLE IF NOT EXISTS audio_studio_section_source_pins (
        project_row_id BIGINT NOT NULL,
        artifact_id TEXT NOT NULL,
        user_id TEXT NOT NULL,
        PRIMARY KEY (project_row_id, artifact_id),
        FOREIGN KEY (project_row_id, artifact_id)
            REFERENCES audio_studio_artifacts (project_row_id, artifact_id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS audio_studio_ready_export_attempts (
        attempt_id TEXT PRIMARY KEY NOT NULL,
        project_row_id BIGINT NOT NULL REFERENCES audio_studio_projects (id),
        user_id TEXT NOT NULL,
        user_uuid TEXT NOT NULL,
        job_uuid TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('active','retired','expired','published','published_clean'))
    );
    CREATE INDEX IF NOT EXISTS idx_audio_studio_ready_attempts_expiry
        ON audio_studio_ready_export_attempts (user_id, state, expires_at);
"""


def _create_collection_content_tables(backend: DatabaseBackend) -> None:
    """Give new or existing PostgreSQL ledgers enforced owner policies before committing schema setup."""
    if backend.backend_type == BackendType.POSTGRESQL:
        schema = POSTGRES_CONTENT_DDL + READING_IMPORT_RECEIPT_DDL + QUICK_INGEST_PLAN_DDL + _SECTION_AUDIO_DDL
        schema += reading_bookmark_store.ledger_schema(postgres=True)
        schema += personal_collections.schema(postgres=True)
        schema += reading_content_schema.ledger_schema(postgres=True) + "\n".join(
            build_quick_ingest_plan_rls_sql() + build_collections_owner_rls_sql()
        )
        with backend.transaction() as conn:
            backend.create_tables(schema, connection=conn)
            _validate_postgres_plan_policies(backend, connection=conn)
    else:
        backend.create_tables(
            SQLITE_CONTENT_DDL + READING_IMPORT_RECEIPT_DDL + QUICK_INGEST_PLAN_DDL + _SECTION_AUDIO_DDL
            + reading_bookmark_store.ledger_schema(postgres=False)
            + personal_collections.schema(postgres=False)
            + reading_content_schema.ledger_schema(postgres=False)
        )


@_decorate_collections_public_operations
class CollectionsDatabase:
    """Adapter for Collections tables stored in the per-user Media DB."""

    OUTPUT_PURGE_PAGE_SIZE = 250
    _bootstrapped_backend_targets: set[str] = set()

    def __init__(
        self, user_id: int | str, backend: DatabaseBackend | None = None, *, _initialize_schema: bool = True,
    ):
        self.user_id = str(user_id)
        self._owns_backend = False
        self._local = threading.local()
        self._backend: DatabaseBackend
        self._uses_shared_content_backend = False
        self._backend_refresh_suspended = False
        if backend is None:
            backend, uses_shared_backend = self._resolve_backend()
            self._uses_shared_content_backend = uses_shared_backend
        else:
            self._owns_backend = False
        self._backend = backend
        self._fts_available = False
        self._fts_supports_direct_delete = True
        if not _initialize_schema:
            return
        if self._backend.backend_type == BackendType.POSTGRESQL:
            self._bootstrap_current_postgres_catalog(self._backend)
        else:
            # SQLite replayed the schema on every construction -- roughly 85 DDL
            # statements, and this class is built per request. It is
            # de-duplicated on the database's *file identity* rather than the
            # Postgres target key, which for SQLite is just a path: a database
            # deleted and recreated at that path must be set up again.
            ensure_once(
                "collections",
                getattr(getattr(self._backend, "config", None), "sqlite_path", None),
                self._ensure_schema_and_tag_identity,
                verify=lambda: (
                    self._collections_schema_present() and render_removals_ready(self._backend)
                    and output_versions_ready(self._backend)
                ),
            )
            self._initialize_owner_data()

    @classmethod
    def for_user(cls, user_id: int | str) -> CollectionsDatabase:
        return cls(user_id=user_id)

    @classmethod
    def from_backend(cls, user_id: int | str, backend: DatabaseBackend) -> CollectionsDatabase:
        """Construct using an existing backend (avoids path resolution and int casting)."""
        return cls(user_id=user_id, backend=backend)

    @classmethod
    @contextlib.contextmanager
    def existing_for_audio_studio_purge(
        cls, user_id: int, *, read_only: bool,
    ) -> Generator[CollectionsDatabase, None, None]:
        """Open the configured catalog without creating or migrating it."""
        parser = load_comprehensive_config()
        content = load_content_db_settings(parser)
        with contextlib.ExitStack() as stack:
            if content.backend_type == BackendType.POSTGRESQL:
                backend = get_content_backend(parser)
                if backend is None:
                    raise DatabaseError("PostgreSQL content backend unavailable")
            elif content.backend_type == BackendType.SQLITE:
                path = DatabasePaths.resolve_user_base_directory(user_id) / DatabasePaths.MEDIA_DB_NAME
                if not path.is_file():
                    raise KeyError("audio_studio_project_not_found")
                mode = "ro" if read_only else "rw"
                backend = DatabaseBackendFactory.create_backend(DatabaseConfig(
                    backend_type=BackendType.SQLITE, sqlite_path=path.as_uri() + f"?mode={mode}", sqlite_wal_mode=False,
                ))
                stack.callback(release_managed_backend, backend)
            else:
                raise DatabaseError("Audio Studio Collections backend unavailable")
            yield cls(user_id, backend, _initialize_schema=False)

    @property
    def backend(self) -> DatabaseBackend:
        pinned_backend = self._get_pinned_backend()
        if pinned_backend is not None:
            return pinned_backend
        return self._refresh_backend_if_needed()

    @property
    def backend_type(self) -> BackendType:
        return self.backend.backend_type

    def _refresh_backend_if_needed(self) -> DatabaseBackend:
        if not self._uses_shared_content_backend:
            return self._backend
        if self._backend_refresh_suspended:
            return self._backend

        previous_owns_backend = self._owns_backend
        current_key = self._backend_target_key(self._backend)
        refreshed_backend, uses_shared_backend = self._resolve_backend()
        refreshed_key = self._backend_target_key(refreshed_backend)

        # A transient refresh failure must not demote an active shared backend
        # to a new SQLite backend mid-operation.
        if not uses_shared_backend or refreshed_backend.backend_type != BackendType.POSTGRESQL:
            self._owns_backend = previous_owns_backend
            if refreshed_backend is not self._backend:
                with contextlib.suppress(_COLLECTIONS_NONCRITICAL_EXCEPTIONS):
                    refreshed_backend.get_pool().close_all()
            logger.warning(
                "CollectionsDatabase refresh fell back to a non-shared backend while {} remained active; keeping the current backend",
                current_key or "<unknown>",
            )
            return self._backend

        if (
            uses_shared_backend
            and refreshed_backend.backend_type == BackendType.POSTGRESQL
            and refreshed_key != current_key
        ):
            self._bootstrap_current_postgres_catalog(refreshed_backend)

        self._uses_shared_content_backend = uses_shared_backend
        self._backend = refreshed_backend
        return self._backend

    def _bootstrap_current_postgres_catalog(self, backend: DatabaseBackend) -> None:
        """An in-place restore can predate output tracking while retaining its cached target identity."""
        if not render_removals_ready(backend) or not output_versions_ready(backend):
            type(self)._bootstrapped_backend_targets.discard(self._backend_target_key(backend))
        self._ensure_bootstrap_for_backend(backend)

    @staticmethod
    def _backend_target_key(backend: DatabaseBackend | None) -> str | None:
        key = backend_target_key(backend)
        if key and backend is not None and backend.backend_type == BackendType.POSTGRESQL:
            user = getattr(getattr(backend, "config", None), "pg_user", None)
            return f"{key}:role:{user or ''}"
        return key

    @staticmethod
    def _postgres_schema_state(backend: DatabaseBackend) -> tuple[bool, bool]:
        """Read migration authority and upgrade markers, including after an in-place restore."""
        row = backend.execute(_POSTGRES_COLLECTIONS_AUTHORITY_SQL).first
        if not row or type(row.get("can_migrate")) is not bool or type(row.get("schema_current")) is not bool:
            raise DatabaseError("Collections PostgreSQL schema authority is unavailable")
        if not row["can_migrate"] and not row["schema_current"]:
            raise DatabaseError("Collections PostgreSQL schema requires owner migration")
        return row["can_migrate"], row["schema_current"]

    @staticmethod
    def _validate_postgres_runtime_schema(backend: DatabaseBackend) -> None:
        """Admit only tenant-isolated ledgers, readable canonical columns and valid unique arbiters."""
        _validate_postgres_plan_policies(backend)
        if not render_removals_ready(backend):
            raise DatabaseError("Collections presentation render removal tracking requires owner migration")
        if not output_versions_ready(backend):
            raise DatabaseError("Collections Watchlist output versions require owner migration")
        access = backend.execute(
            "SELECT has_table_privilege(current_user, 'public.watchlist_output_versions', 'INSERT') AND "
            "has_table_privilege(current_user, 'public.watchlist_output_versions', 'UPDATE') AS ready"
        ).first
        if not access or not access["ready"]:
            raise DatabaseError("Collections Watchlist output version grants require owner migration")
        _validate_file_export_access(backend)
        columns = backend.execute(
            "SELECT table_name,column_name, "
            "has_column_privilege(current_user,format('%I.%I',table_schema,table_name),column_name,'SELECT') "
            "AS readable FROM information_schema.columns WHERE table_schema='public'"
        ).rows
        readable: dict[str, set[str]] = {}
        for row in columns:
            if row["readable"] is True:
                readable.setdefault(row["table_name"], set()).add(row["column_name"])
        for table, (required, _primary) in _POSTGRES_COLLECTIONS_SCHEMA.items():
            if not set(required.split()) <= readable.get(table, set()):
                raise DatabaseError("Collections PostgreSQL columns require owner migration")
        indexes = backend.execute(
            """
            SELECT relation.relname AS table_name,index_relation.relname AS index_name,
                   indexes.indisunique AND indexes.indisvalid AND indexes.indisready
                     AND indexes.indimmediate AS ready,
                   indexes.indisprimary AS is_primary,
                   ARRAY(SELECT attribute.attname::text
                         FROM unnest(indexes.indkey) WITH ORDINALITY AS key_part(number,position)
                         LEFT JOIN pg_attribute AS attribute ON attribute.attrelid=indexes.indrelid
                           AND attribute.attnum=key_part.number
                         WHERE key_part.position<=indexes.indnkeyatts ORDER BY key_part.position) AS columns,
                   pg_get_expr(indexes.indpred,indexes.indrelid) AS predicate,
                   indexes.indexprs IS NULL AS plain
            FROM pg_index AS indexes
            JOIN pg_class AS index_relation ON index_relation.oid=indexes.indexrelid
            JOIN pg_class AS relation ON relation.oid=indexes.indrelid
            JOIN pg_namespace AS namespace ON namespace.oid=relation.relnamespace
            WHERE namespace.nspname='public'
            """
        ).rows
        if not any(
            row["table_name"] == COLLECTION_TAGS.table and row["index_name"] == COLLECTION_TAGS.identity_index
            and row["ready"] is True for row in indexes
        ):
            raise DatabaseError("Collections PostgreSQL tag identity requires owner migration")
        if any(row["index_name"] == "ux_outputs_user_idempotency" for row in indexes):
            raise DatabaseError("Collections legacy output idempotency requires owner migration")
        valid = [row for row in indexes if row["ready"] is True and row["plain"] is True]
        for table, (_columns, primary) in _POSTGRES_COLLECTIONS_SCHEMA.items():
            if primary and not any(
                row["table_name"] == table
                and row["is_primary"] is True
                and tuple(row["columns"]) == tuple(primary.split())
                and row["predicate"] is None
                for row in valid
            ):
                raise DatabaseError("Collections PostgreSQL primary keys require owner migration")
        for table, required_keys in _POSTGRES_COLLECTIONS_UNIQUE_KEYS.items():
            for keys in required_keys:
                if not any(
                    row["table_name"] == table and tuple(row["columns"]) == tuple(keys.split()) and row["predicate"] is None
                    for row in valid
                ):
                    raise DatabaseError("Collections PostgreSQL unique keys require owner migration")
        by_name = {row["index_name"]: row for row in valid}
        for name, (table, keys, predicate) in _POSTGRES_COLLECTIONS_UNIQUE_INDEXES.items():
            row = by_name.get(name)
            if row is None or row["table_name"] != table or tuple(row["columns"]) != tuple(keys.split()):
                raise DatabaseError("Collections PostgreSQL unique indexes require owner migration")
            actual = row["predicate"]
            if not _postgres_predicate_matches(actual, predicate):
                raise DatabaseError("Collections PostgreSQL unique predicates require owner migration")

    def _get_pinned_backend(self) -> DatabaseBackend | None:
        return getattr(self._local, "backend_pin", None)

    def _collections_schema_present(self) -> bool:
        """Cheap check that this database still has the collections tables.

        Test fixtures delete and recreate the database at a fixed path, and a
        filesystem may reuse the inode, so file identity alone can produce a
        false memo hit. A catalogue lookup catches that, and is still far
        cheaper than replaying the whole schema.

        Checks a set spanning the whole of ``ensure_schema()`` rather than one
        table, so a database holding only part of the schema is rebuilt instead
        of being accepted. ``audio_studio_idempotency_keys`` is the last table
        the routine creates. Failures propagate to :func:`ensure_once`, which
        logs them and rebuilds. The pending-audiobook index also distinguishes a
        restored pre-upgrade snapshot that already had every required table.
        """
        expected_indexes = (*_COLLECTIONS_MIGRATED_INDEXES, "idx_outputs_pending_purge", _ENRICHMENT_INDEX)
        table_placeholders = ", ".join("?" for _ in _COLLECTIONS_REQUIRED_TABLES)
        index_placeholders = ", ".join("?" for _ in expected_indexes)
        rows = self._backend.execute(
            f"SELECT name FROM sqlite_master WHERE (type='table' AND name IN ({table_placeholders})) "  # nosec B608
            f"OR (type='index' AND name IN ({index_placeholders})) "
            "OR (type='index' AND tbl_name='audiobook_projects' "
            "AND name IN ('idx_audiobook_projects_pending_id', 'idx_audiobook_settings_id'))",
            (*_COLLECTIONS_REQUIRED_TABLES, *expected_indexes),
        )
        # QueryResult yields dict rows, so the column has to be named:
        # row[0] raises KeyError, which ensure_once() swallows as "absent"
        # and then replays the whole schema on every single call.
        found = {row["name"] for row in rows}
        if not (
            found.issuperset(_COLLECTIONS_REQUIRED_TABLES)
            and found.issuperset(expected_indexes)
            and {"idx_audiobook_projects_pending_id", "idx_audiobook_settings_id"} <= found
        ):
            return False
        # A warm adapter skips ensure_schema(), so it must inspect this file's
        # actual FTS format before choosing its update/delete operations.
        search_tables = self._backend.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'table' "
            "AND name IN ('content_items_fts', 'collections_fts_migrations')"
        ).rows
        by_name = {row["name"]: row["sql"] for row in search_tables}
        self._set_sqlite_fts_capabilities(by_name.get("content_items_fts"))
        return not self._fts_available or "collections_fts_migrations" in by_name

    def _ensure_audiobook_pending_index(self, backend: DatabaseBackend | None = None) -> None:
        """Create the pending-audiobook partial index last so it only exists after full migration."""
        target = backend or self.backend
        target.execute(
            "CREATE INDEX IF NOT EXISTS idx_audiobook_projects_pending_id ON audiobook_projects(user_id, id) WHERE "
            + _PENDING_AUDIOBOOK_PROJECT_ID
        )

    def _ensure_schema_and_tag_identity(self) -> None:
        self._create_schema_tables()
        if not self._fts_available:
            ensure_tag_identity(self.backend, COLLECTION_TAGS)
        else:
            # One SQLite transaction (the merge's own joins it on the thread's connection): the
            # index gates the merge, so it must not commit unless the FTS rebuild does too.
            with self.backend.transaction() as conn:
                merged = ensure_tag_identity(self.backend, COLLECTION_TAGS)
                # Older writes could commit fields or links without the matching FTS text.
                # A contentless index cannot recover the old tokens from the row itself.
                # Record the one-time rebuild in its transaction so interruptions can retry.
                self.backend.execute(
                    "CREATE TABLE IF NOT EXISTS collections_fts_migrations (name TEXT PRIMARY KEY)", connection=conn
                )
                repair = self.backend.execute(
                    "INSERT INTO collections_fts_migrations (name) VALUES (?) ON CONFLICT (name) DO NOTHING RETURNING name",
                    ("atomic_item_tag_edits",), connection=conn,
                ).first
                if merged or repair:
                    self._rebuild_content_fts(connection=conn)
        self._ensure_audiobook_pending_index(self.backend)

    def _rebuild_content_fts(self, batch_size: int = 500, *, connection: Any | None = None) -> None:
        """Re-index every content item from its authoritative fields and links.

        The contentless FTS table can only drop a row given the exact text it indexed, which a
        merge no longer has, so the index is cleared and rebuilt from current rows, in batches.
        Errors propagate so the caller's transaction rolls the merge back with it.
        """
        clear = (
            "DELETE FROM content_items_fts"
            if self._fts_supports_direct_delete
            else "INSERT INTO content_items_fts(content_items_fts) VALUES('delete-all')"
        )
        self.backend.execute(clear, (), connection=connection)
        last_id = 0
        while rows := self.backend.execute(
            "SELECT id, title, summary, notes, metadata_json FROM content_items WHERE id > ? ORDER BY id LIMIT ?",
            (last_id, batch_size), connection=connection,
        ).rows:
            tags_map = self._fetch_tags_for_item_ids([int(row["id"]) for row in rows], connection=connection)
            for row in rows:
                last_id = int(row["id"])
                metadata_text = self._build_content_fts_metadata_text(
                    notes=row.get("notes"),
                    tags=tags_map.get(last_id, []),
                    metadata_json=row.get("metadata_json"),
                )
                self.backend.execute(
                    "INSERT INTO content_items_fts(rowid, title, summary, metadata) VALUES (?, ?, ?, ?)",
                    (last_id, row.get("title") or "", row.get("summary") or "", metadata_text), connection=connection,
                )

    def _initialize_owner_data(self) -> None:
        """Reconcile this owner's legacy identifiers and current template files."""
        self._backfill_audiobook_project_ids()
        self._seed_watchlists_output_templates()

    def _migrate_postgres_schema(self, backend: DatabaseBackend) -> None:
        # Existing schema helpers use the pool and own their transactions. The
        # independent lock session leaves even a size-one pool free for that work.
        guard = backend.connect()
        try:
            with backend.transaction(connection=guard) as conn:
                backend.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended('tldw.collections.schema', 0))",
                    connection=conn,
                )
                self._create_schema_tables()
                ensure_tag_identity(backend, COLLECTION_TAGS)
                self._ensure_audiobook_pending_index(backend)
        finally:
            backend.disconnect(guard)

    def _ensure_bootstrap_for_backend(self, backend: DatabaseBackend) -> None:
        if backend.backend_type != BackendType.POSTGRESQL:
            return
        previous_suspend = self._backend_refresh_suspended
        self._backend_refresh_suspended = True
        try:
            self._backend = backend
            can_migrate, schema_current = self._postgres_schema_state(backend)
            if can_migrate:
                key = self._backend_target_key(backend)
                if not schema_current:
                    type(self)._bootstrapped_backend_targets.discard(key)
                if not schema_current or key not in type(self)._bootstrapped_backend_targets:
                    self._migrate_postgres_schema(backend)
                    if key:
                        type(self)._bootstrapped_backend_targets.add(key)
            else:
                self._validate_postgres_runtime_schema(backend)
            self._initialize_owner_data()
        finally:
            self._backend_refresh_suspended = previous_suspend

    def _resolve_backend(self) -> tuple[DatabaseBackend, bool]:
        resolved = get_content_backend(load_comprehensive_config())
        if resolved is not None:
            self._owns_backend = False
            return resolved, True

        db_path = str(DatabasePaths.get_media_db_path(int(self.user_id)))
        cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=db_path)
        self._owns_backend = True
        return DatabaseBackendFactory.create_backend(cfg), False

    def close(self) -> None:
        """Release backend connections if this instance owns the backend."""
        if not self._owns_backend:
            return
        self._owns_backend = False
        if (
            getattr(self._backend, "backend_type", None) == BackendType.SQLITE
            and is_factory_managed_backend(self._backend)
        ):
            release_managed_backend(self._backend)
            return
        try:
            self._backend.get_pool().close_all()
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("collections_db: failed to close backend for user {}: {}", self.user_id, exc)

    def __enter__(self) -> CollectionsDatabase:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    @contextlib.contextmanager
    def _operation_backend_pin(self) -> Generator[DatabaseBackend, None, None]:
        previous_backend = self._get_pinned_backend()
        if previous_backend is None:
            self._local.backend_pin = self._refresh_backend_if_needed()
        try:
            yield self._local.backend_pin
        finally:
            if previous_backend is None:
                with contextlib.suppress(AttributeError):
                    del self._local.backend_pin
            else:
                self._local.backend_pin = previous_backend

    @contextlib.contextmanager
    def transaction(self) -> Generator[Any, None, None]:
        """Pin the active backend for the duration of a transactional operation."""
        backend = self.backend
        previous_backend = self._get_pinned_backend()
        self._local.backend_pin = backend
        try:
            with backend.transaction() as conn:
                yield conn
        finally:
            if previous_backend is None:
                with contextlib.suppress(AttributeError):
                    del self._local.backend_pin
            else:
                self._local.backend_pin = previous_backend

    @contextlib.contextmanager
    def _read_snapshot(self) -> Generator[Any, None, None]:
        """Yield one non-blocking, cross-statement read snapshot."""
        backend = self.backend
        pool = backend.get_pool()
        connection = pool.get_connection()
        previous_autocommit: bool | None = None
        primary_failure: BaseException | None = None
        owns_snapshot = True
        try:
            if backend.backend_type == BackendType.POSTGRESQL:
                # Pool checkout applies session-scoped RLS settings using SQL,
                # which starts an implicit transaction. Commit that setup
                # before beginning the read transaction at its required
                # isolation level. Temporarily enabling autocommit prevents
                # psycopg from emitting a plain BEGIN before our explicit one.
                connection.commit()
                previous_autocommit = bool(connection.autocommit)
                connection.autocommit = True
                with connection.cursor() as cursor:
                    cursor.execute(
                        "BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"
                    )
            else:
                owns_snapshot = not bool(
                    getattr(connection, "in_transaction", False)
                )
                if owns_snapshot:
                    connection.execute("BEGIN DEFERRED")
            yield connection
        except BaseException as exc:  # noqa: BLE001 - preserve primary failure
            primary_failure = exc
            raise
        finally:
            cleanup_failure: BaseException | None = None
            if owns_snapshot:
                try:
                    connection.rollback()
                except BaseException as exc:  # noqa: BLE001 - preserve primary failure
                    cleanup_failure = exc
            if previous_autocommit is not None:
                try:
                    connection.autocommit = previous_autocommit
                except BaseException as exc:  # noqa: BLE001
                    cleanup_failure = cleanup_failure or exc
            try:
                pool.return_connection(connection)
            except BaseException as exc:  # noqa: BLE001
                cleanup_failure = cleanup_failure or exc
            if cleanup_failure is not None:
                if primary_failure is not None:
                    logger.bind(
                        exception_type=type(cleanup_failure).__name__
                    ).warning("Collections read snapshot cleanup failed")
                elif not isinstance(cleanup_failure, Exception):
                    raise cleanup_failure
                else:
                    raise DatabaseError("Collections read snapshot cleanup failed") from None

    def _execute_insert(self, query: str, params: tuple[Any, ...], connection: Any | None = None) -> Any:
        if self.backend.backend_type == BackendType.POSTGRESQL:
            prepared_query, prepared_params = prepare_backend_statement(
                BackendType.POSTGRESQL,
                query,
                params,
                apply_default_transform=True,
                ensure_returning=True,
            )
            return self.backend.execute(prepared_query, prepared_params, connection=connection)
        return self.backend.execute(query, params, connection=connection)

    @staticmethod
    def _extract_lastrowid(result: Any) -> int | None:
        try:
            if result is None:
                return None
            lastrowid = getattr(result, "lastrowid", None)
            if lastrowid:
                return int(lastrowid)
            first = getattr(result, "first", None)
            if isinstance(first, dict) and first.get("id") is not None:
                return int(first.get("id"))
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
            return None
        return None

    @staticmethod
    def _coerce_bool_flag(value: Any, *, postgres: bool) -> Any:
        if postgres:
            return bool(value)
        return 1 if value else 0

    @staticmethod
    def _coerce_bool_setting(value: Any, default: bool) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        raw = str(value).strip().lower()
        if is_truthy(raw):
            return True
        if raw in {"0", "false", "no", "off", "n"}:
            return False
        return default

    @staticmethod
    def _seeded_template_hash(body: str, description: str | None, fmt: str, type_: str) -> str | None:
        payload = json.dumps(
            {
                "body": body or "",
                "description": description or "",
                "format": fmt or "",
                "type": type_ or "",
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hash_text_sha256(payload)

    def _sqlite_columns(self, table: str) -> set[str]:
        if self.backend.backend_type != BackendType.SQLITE:
            return set()
        if table not in _SQLITE_PRAGMA_TABLES:
            return set()
        try:
            result = self.backend.execute(f"PRAGMA table_info({table})", ())
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__[:80]).error(
                "Collections SQLite schema inspection failed for table {}", table
            )
            return set()
        columns: set[str] = set()
        for row in result.rows:
            name = row.get("name")
            if name:
                columns.add(str(name))
        return columns

    def _table_columns(self, table: str) -> set[str]:
        if self.backend.backend_type == BackendType.SQLITE:
            return self._sqlite_columns(table)
        return {
            str(row["name"])
            for row in self.backend.get_table_info(table)
            if row.get("name")
        }

    def _index_audiobook_settings(self) -> None:
        """Fill pre-upgrade aliases in bounded pages without overwriting concurrent edits."""
        after_id = 0
        while True:
            rows = self.backend.execute(
                "SELECT id, settings_json FROM audiobook_projects "
                "WHERE user_id = ? AND settings_project_key IS NULL AND id > ? ORDER BY id LIMIT 250",
                (self.user_id, after_id),
            ).rows
            if not rows:
                return
            self.backend.execute_many(
                "UPDATE audiobook_projects SET settings_project_key = ? "
                "WHERE user_id = ? AND id = ? AND settings_project_key IS NULL "
                "AND COALESCE(settings_json, '') = ?",
                [
                    (
                        _project_alias_key(_settings_project_id(row["settings_json"])),
                        self.user_id, row["id"], row["settings_json"] or "",
                    )
                    for row in rows
                ],
            )
            if len(rows) < 250:
                return
            after_id = rows[-1]["id"]

    def _backfill_audiobook_project_ids(self) -> int:
        """Reconcile only this owner's previously unexamined settings revisions."""
        try:
            rows = self.backend.execute(
                "SELECT id, settings_json, updated_at FROM audiobook_projects WHERE user_id = ? AND "  # nosec B608 -- constant index predicate, bound owner
                + _PENDING_AUDIOBOOK_PROJECT_ID,
                (self.user_id,),
            ).rows
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("collections: audiobook project reconciliation unavailable: {}", type(exc).__name__)
            return 0
        updated = 0
        for row in rows:
            project_id = _settings_project_id(row["settings_json"]) or None
            try:
                result = self.backend.execute(
                    "UPDATE audiobook_projects SET project_id = COALESCE(?, project_id), "  # nosec B608 -- constant index predicate, bound values
                    "project_id_checked_at = updated_at WHERE id = ? AND user_id = ? "
                    "AND updated_at = ? AND settings_json = ? AND " + _PENDING_AUDIOBOOK_PROJECT_ID,
                    (project_id, row["id"], self.user_id, row["updated_at"], row["settings_json"]),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("collections: audiobook project reconciliation deferred: {}", type(exc).__name__)
                continue
            if project_id is not None:
                updated += result.rowcount
        self._index_audiobook_settings()
        if updated:
            logger.debug("collections backfill: audiobook_projects.project_id updated {} rows", updated)
        return updated

    def _ensure_output_idempotency_index(self) -> None:
        """Replace the legacy output idempotency index without coupling both DDL steps."""
        try:
            self.backend.execute("DROP INDEX IF EXISTS ux_outputs_user_idempotency", ())
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            if _is_backfill_noop_error(exc):
                logger.debug("collections backfill: legacy output idempotency index already absent")
            else:
                raise

        active_output_predicate = (
            "idempotency_key IS NOT NULL AND deleted = FALSE"
            if self.backend.backend_type == BackendType.POSTGRESQL
            else "idempotency_key IS NOT NULL AND deleted = 0"
        )
        try:
            self.backend.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_outputs_user_idempotency_active "
                f"ON outputs(user_id, idempotency_key) WHERE {active_output_predicate}",
                (),
            )
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            if _is_backfill_noop_error(exc):
                logger.debug("collections backfill: active output idempotency index already exists")
            else:
                raise

    def ensure_schema(self) -> None:
        """Create tables if they do not already exist."""
        backend = self.backend
        if backend.backend_type == BackendType.POSTGRESQL:
            can_migrate, _ = self._postgres_schema_state(backend)
            if can_migrate:
                self._migrate_postgres_schema(backend)
            else:
                self._validate_postgres_runtime_schema(backend)
        else:
            self._create_schema_tables()
            self._ensure_audiobook_pending_index(backend)
        self._backfill_audiobook_project_ids()

    def _ensure_audiobook_identity_columns(self) -> None:
        """Upgrade owner-scoped primary and legacy project lookups on both stores."""
        audiobook_project_columns = self._table_columns("audiobook_projects")
        # Unchecked legacy settings remain eligible when an owner edits the
        # project. Keep the request-time lookup proportional to pending work.
        for column in ("project_id", "project_id_checked_at", "settings_project_key"):
            if column not in audiobook_project_columns:
                try:
                    self.backend.execute(f"ALTER TABLE audiobook_projects ADD COLUMN {column} TEXT")
                except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                    # Another SQLite process may have migrated this file concurrently.
                    if not _is_backfill_noop_error(exc):
                        raise
        self.backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_audiobook_projects_project_id ON audiobook_projects(user_id, project_id)"
        )
        self.backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_audiobook_settings_id ON audiobook_projects(user_id, settings_project_key, id)"
        )

    @staticmethod
    def _audio_studio_ddl_postgres() -> str:
        """Audio Studio DDL tail, appended verbatim to the schema DDL."""
        return """CREATE TABLE IF NOT EXISTS audio_studio_projects (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                title TEXT NOT NULL,
                workflow TEXT NOT NULL,
                status TEXT NOT NULL,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                archived_at TEXT,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                deleted_at TEXT,
                retention_until TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_projects_user_project_id
                ON audio_studio_projects(user_id, project_id);
            CREATE INDEX IF NOT EXISTS idx_audio_studio_projects_user_updated
                ON audio_studio_projects(user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS audio_studio_project_revisions (
                id BIGSERIAL PRIMARY KEY,
                revision_id TEXT NOT NULL,
                project_row_id BIGINT NOT NULL,
                user_id TEXT NOT NULL,
                parent_revision_id TEXT,
                mutation_kind TEXT NOT NULL,
                resource_kind TEXT NOT NULL,
                resource_id TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_revisions_user_revision_id
                ON audio_studio_project_revisions(user_id, revision_id);
            CREATE INDEX IF NOT EXISTS idx_audio_studio_revisions_project
                ON audio_studio_project_revisions(project_row_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS audio_studio_sections (
                id BIGSERIAL PRIMARY KEY,
                project_row_id BIGINT NOT NULL,
                section_id TEXT NOT NULL,
                workflow TEXT NOT NULL,
                title TEXT,
                body_text TEXT,
                speaker_id TEXT,
                order_index INTEGER NOT NULL,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                archived_at TEXT,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_sections_project_section
                ON audio_studio_sections(project_row_id, section_id);

            CREATE TABLE IF NOT EXISTS audio_studio_tracks (
                id BIGSERIAL PRIMARY KEY,
                project_row_id BIGINT NOT NULL,
                track_id TEXT NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                order_index INTEGER NOT NULL,
                muted BOOLEAN NOT NULL DEFAULT FALSE,
                solo BOOLEAN NOT NULL DEFAULT FALSE,
                volume DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                archived_at TEXT,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_tracks_project_track
                ON audio_studio_tracks(project_row_id, track_id);

            CREATE TABLE IF NOT EXISTS audio_studio_clips (
                id BIGSERIAL PRIMARY KEY,
                project_row_id BIGINT NOT NULL,
                clip_id TEXT NOT NULL,
                section_id TEXT,
                track_id TEXT NOT NULL,
                title TEXT,
                clip_type TEXT NOT NULL,
                start_ms BIGINT NOT NULL DEFAULT 0,
                duration_ms BIGINT,
                volume DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                fade_in_ms BIGINT NOT NULL DEFAULT 0,
                fade_out_ms BIGINT NOT NULL DEFAULT 0,
                muted BOOLEAN NOT NULL DEFAULT FALSE,
                artifact_id TEXT,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                archived_at TEXT,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_clips_project_clip
                ON audio_studio_clips(project_row_id, clip_id);

            CREATE TABLE IF NOT EXISTS audio_studio_artifacts (
                id BIGSERIAL PRIMARY KEY,
                project_row_id BIGINT NOT NULL,
                artifact_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                provider TEXT,
                output_id BIGINT,
                storage_path TEXT,
                mime_type TEXT,
                size_bytes BIGINT,
                source_resource_kind TEXT,
                source_resource_id TEXT,
                source_revision_id TEXT,
                content_hash TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                archived_at TEXT,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_artifacts_project_artifact
                ON audio_studio_artifacts(project_row_id, artifact_id);

            CREATE TABLE IF NOT EXISTS audio_studio_generation_jobs (
                id BIGSERIAL PRIMARY KEY,
                project_row_id BIGINT NOT NULL,
                job_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                operation TEXT NOT NULL,
                target_resource_kind TEXT NOT NULL,
                target_resource_id TEXT NOT NULL,
                target_revision_id TEXT NOT NULL,
                idempotency_key TEXT,
                status TEXT NOT NULL,
                request_json TEXT NOT NULL,
                result_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_generation_jobs_project_job
                ON audio_studio_generation_jobs(project_row_id, job_id);
            CREATE INDEX IF NOT EXISTS idx_audio_studio_generation_jobs_project_status
                ON audio_studio_generation_jobs(project_row_id, status);

            CREATE TABLE IF NOT EXISTS audio_studio_idempotency_keys (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                user_id TEXT NOT NULL,
                project_row_id BIGINT,
                request_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, key, user_id)
            );
            """

    @staticmethod
    def _audio_studio_ddl_sqlite() -> str:
        """Audio Studio DDL tail, appended verbatim to the schema DDL."""
        return """CREATE TABLE IF NOT EXISTS audio_studio_projects (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                project_id TEXT NOT NULL,
                title TEXT NOT NULL,
                workflow TEXT NOT NULL,
                status TEXT NOT NULL,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                archived_at TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT,
                retention_until TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_projects_user_project_id
                ON audio_studio_projects(user_id, project_id);
            CREATE INDEX IF NOT EXISTS idx_audio_studio_projects_user_updated
                ON audio_studio_projects(user_id, updated_at DESC);

            CREATE TABLE IF NOT EXISTS audio_studio_project_revisions (
                id INTEGER PRIMARY KEY,
                revision_id TEXT NOT NULL,
                project_row_id INTEGER NOT NULL,
                user_id TEXT NOT NULL,
                parent_revision_id TEXT,
                mutation_kind TEXT NOT NULL,
                resource_kind TEXT NOT NULL,
                resource_id TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_revisions_user_revision_id
                ON audio_studio_project_revisions(user_id, revision_id);
            CREATE INDEX IF NOT EXISTS idx_audio_studio_revisions_project
                ON audio_studio_project_revisions(project_row_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS audio_studio_sections (
                id INTEGER PRIMARY KEY,
                project_row_id INTEGER NOT NULL,
                section_id TEXT NOT NULL,
                workflow TEXT NOT NULL,
                title TEXT,
                body_text TEXT,
                speaker_id TEXT,
                order_index INTEGER NOT NULL,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                archived_at TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_sections_project_section
                ON audio_studio_sections(project_row_id, section_id);

            CREATE TABLE IF NOT EXISTS audio_studio_tracks (
                id INTEGER PRIMARY KEY,
                project_row_id INTEGER NOT NULL,
                track_id TEXT NOT NULL,
                name TEXT NOT NULL,
                kind TEXT NOT NULL,
                order_index INTEGER NOT NULL,
                muted INTEGER NOT NULL DEFAULT 0,
                solo INTEGER NOT NULL DEFAULT 0,
                volume REAL NOT NULL DEFAULT 1.0,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                archived_at TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_tracks_project_track
                ON audio_studio_tracks(project_row_id, track_id);

            CREATE TABLE IF NOT EXISTS audio_studio_clips (
                id INTEGER PRIMARY KEY,
                project_row_id INTEGER NOT NULL,
                clip_id TEXT NOT NULL,
                section_id TEXT,
                track_id TEXT NOT NULL,
                title TEXT,
                clip_type TEXT NOT NULL,
                start_ms INTEGER NOT NULL DEFAULT 0,
                duration_ms INTEGER,
                volume REAL NOT NULL DEFAULT 1.0,
                fade_in_ms INTEGER NOT NULL DEFAULT 0,
                fade_out_ms INTEGER NOT NULL DEFAULT 0,
                muted INTEGER NOT NULL DEFAULT 0,
                artifact_id TEXT,
                settings_json TEXT NOT NULL DEFAULT '{}',
                current_revision_id TEXT,
                archived_at TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_clips_project_clip
                ON audio_studio_clips(project_row_id, clip_id);

            CREATE TABLE IF NOT EXISTS audio_studio_artifacts (
                id INTEGER PRIMARY KEY,
                project_row_id INTEGER NOT NULL,
                artifact_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                provider TEXT,
                output_id INTEGER,
                storage_path TEXT,
                mime_type TEXT,
                size_bytes INTEGER,
                source_resource_kind TEXT,
                source_resource_id TEXT,
                source_revision_id TEXT,
                content_hash TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                archived_at TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_artifacts_project_artifact
                ON audio_studio_artifacts(project_row_id, artifact_id);

            CREATE TABLE IF NOT EXISTS audio_studio_generation_jobs (
                id INTEGER PRIMARY KEY,
                project_row_id INTEGER NOT NULL,
                job_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                operation TEXT NOT NULL,
                target_resource_kind TEXT NOT NULL,
                target_resource_id TEXT NOT NULL,
                target_revision_id TEXT NOT NULL,
                idempotency_key TEXT,
                status TEXT NOT NULL,
                request_json TEXT NOT NULL,
                result_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audio_studio_generation_jobs_project_job
                ON audio_studio_generation_jobs(project_row_id, job_id);
            CREATE INDEX IF NOT EXISTS idx_audio_studio_generation_jobs_project_status
                ON audio_studio_generation_jobs(project_row_id, status);

            CREATE TABLE IF NOT EXISTS audio_studio_idempotency_keys (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                user_id TEXT NOT NULL,
                project_row_id INTEGER,
                request_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, key, user_id)
            );
            """

    def _create_schema_tables(self) -> None:
        if self.backend.backend_type == BackendType.POSTGRESQL:
            ddl = """
            CREATE TABLE IF NOT EXISTS output_templates (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                format TEXT NOT NULL,
                body TEXT NOT NULL,
                description TEXT,
                is_default BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_output_templates_user ON output_templates(user_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_output_templates_user_name ON output_templates(user_id, name);

            CREATE TABLE IF NOT EXISTS reading_highlights (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                item_id BIGINT NOT NULL,
                quote TEXT NOT NULL,
                start_offset INTEGER,
                end_offset INTEGER,
                color TEXT,
                note TEXT,
                created_at TEXT NOT NULL,
                anchor_strategy TEXT NOT NULL DEFAULT 'fuzzy_quote',
                content_hash_ref TEXT,
                context_before TEXT,
                context_after TEXT,
                state TEXT NOT NULL DEFAULT 'active'
            );
            CREATE INDEX IF NOT EXISTS idx_highlights_user_item ON reading_highlights(user_id, item_id);

            CREATE TABLE IF NOT EXISTS outputs (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                job_id BIGINT,
                run_id BIGINT,
                type TEXT NOT NULL,
                title TEXT NOT NULL,
                format TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                metadata_json TEXT,
                workspace_tag TEXT,
                created_at TEXT NOT NULL,
                media_item_id BIGINT,
                chatbook_path TEXT,
                idempotency_key TEXT,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                deleted_at TEXT,
                retention_until TEXT,
                purge_state TEXT,
                purge_keep_identity TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_outputs_user ON outputs(user_id);
            CREATE INDEX IF NOT EXISTS idx_outputs_run ON outputs(run_id);
            -- NOTE: workspace_tag/deleted indexes are created after backfill to avoid schema init failures

            CREATE TABLE IF NOT EXISTS reading_digest_schedules (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                name TEXT,
                cron TEXT NOT NULL,
                timezone TEXT,
                enabled BOOLEAN NOT NULL DEFAULT TRUE,
                require_online BOOLEAN NOT NULL DEFAULT FALSE,
                filters_json TEXT NOT NULL DEFAULT '{}',
                template_id BIGINT,
                template_name TEXT,
                format TEXT NOT NULL DEFAULT 'md',
                retention_days INTEGER,
                last_run_at TEXT,
                next_run_at TEXT,
                last_status TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reading_digest_user ON reading_digest_schedules(user_id);
            CREATE INDEX IF NOT EXISTS idx_reading_digest_tenant ON reading_digest_schedules(tenant_id);

            CREATE TABLE IF NOT EXISTS reminder_tasks (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT,
                link_type TEXT,
                link_id TEXT,
                link_url TEXT,
                schedule_kind TEXT NOT NULL,
                run_at TEXT,
                cron TEXT,
                timezone TEXT,
                enabled BOOLEAN NOT NULL DEFAULT TRUE,
                last_run_at TEXT,
                next_run_at TEXT,
                last_status TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reminder_tasks_user ON reminder_tasks(user_id);
            CREATE INDEX IF NOT EXISTS idx_reminder_tasks_user_enabled ON reminder_tasks(user_id, enabled);

            CREATE TABLE IF NOT EXISTS reminder_task_runs (
                id BIGSERIAL PRIMARY KEY,
                task_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                scheduled_for TEXT,
                job_id TEXT,
                run_slot_utc TEXT NOT NULL,
                run_slot_key TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_reminder_task_runs_task_id ON reminder_task_runs(task_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_reminder_task_runs_slot ON reminder_task_runs(task_id, run_slot_key);

            CREATE TABLE IF NOT EXISTS user_notifications (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                severity TEXT NOT NULL,
                source_task_id TEXT,
                source_task_run_id BIGINT,
                source_job_id TEXT,
                source_domain TEXT,
                source_job_type TEXT,
                link_type TEXT,
                link_id TEXT,
                link_url TEXT,
                dedupe_key TEXT,
                retention_until TEXT,
                archived_at TEXT,
                created_at TEXT NOT NULL,
                read_at TEXT,
                dismissed_at TEXT,
                snooze_task_id TEXT,
                delivery_status TEXT NOT NULL DEFAULT 'pending',
                delivered_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_user_notifications_user_created ON user_notifications(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_user_notifications_user_unread ON user_notifications(user_id, read_at);
            CREATE INDEX IF NOT EXISTS idx_user_notifications_user_link ON user_notifications(user_id, link_type, link_id) WHERE link_id IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS ux_user_notifications_user_dedupe ON user_notifications(user_id, dedupe_key) WHERE dedupe_key IS NOT NULL;
            CREATE TABLE IF NOT EXISTS notification_preferences (
                user_id TEXT PRIMARY KEY,
                reminder_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                job_completed_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                job_failed_enabled BOOLEAN NOT NULL DEFAULT TRUE,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS notification_bridge_state (
                consumer_name TEXT PRIMARY KEY,
                last_event_id BIGINT,
                lease_owner_id TEXT,
                lease_expires_at TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS file_artifacts (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                file_type TEXT NOT NULL,
                title TEXT NOT NULL,
                structured_json TEXT NOT NULL,
                validation_json TEXT NOT NULL,
                export_status TEXT NOT NULL DEFAULT 'none',
                export_format TEXT,
                export_storage_path TEXT,
                export_bytes BIGINT,
                export_content_type TEXT,
                export_job_id TEXT,
                export_expires_at TEXT,
                export_consumed_at TEXT,
                export_generation TEXT NOT NULL DEFAULT '',
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                deleted BOOLEAN NOT NULL DEFAULT FALSE,
                deleted_at TEXT,
                retention_until TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_file_artifacts_user ON file_artifacts(user_id);
            CREATE INDEX IF NOT EXISTS idx_file_artifacts_user_type ON file_artifacts(user_id, file_type);
            CREATE INDEX IF NOT EXISTS idx_file_artifacts_created ON file_artifacts(created_at DESC);

            CREATE TABLE IF NOT EXISTS file_artifact_export_cleanup (
                user_id TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                file_id BIGINT NOT NULL,
                generation TEXT NOT NULL,
                expected_expires_at TEXT,
                due_at TEXT NOT NULL,
                PRIMARY KEY (user_id, storage_path)
            );

            """ + _AUDIOBOOK_PROJECT_DDL.format(key="BIGSERIAL") + """
            CREATE TABLE IF NOT EXISTS audiobook_chapters (
                id BIGSERIAL PRIMARY KEY,
                project_id BIGINT NOT NULL,
                chapter_index INTEGER NOT NULL,
                title TEXT,
                start_offset INTEGER,
                end_offset INTEGER,
                voice_profile_id TEXT,
                speed DOUBLE PRECISION,
                metadata_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_audiobook_chapters_project ON audiobook_chapters(project_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audiobook_chapters_project_index ON audiobook_chapters(project_id, chapter_index);

            CREATE TABLE IF NOT EXISTS audiobook_artifacts (
                id BIGSERIAL PRIMARY KEY,
                project_id BIGINT NOT NULL,
                artifact_type TEXT NOT NULL,
                format TEXT NOT NULL,
                output_id BIGINT NOT NULL,
                metadata_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_audiobook_artifacts_project ON audiobook_artifacts(project_id);
            CREATE INDEX IF NOT EXISTS idx_audiobook_artifacts_output ON audiobook_artifacts(output_id);

            CREATE TABLE IF NOT EXISTS audiobook_voice_profiles (
                profile_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                default_voice TEXT NOT NULL,
                default_speed DOUBLE PRECISION NOT NULL,
                chapter_overrides_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audiobook_voice_profiles_user ON audiobook_voice_profiles(user_id);

            CREATE TABLE IF NOT EXISTS audiobook_output_usage (
                user_id TEXT PRIMARY KEY,
                used_bytes BIGINT NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            """ + self._audio_studio_ddl_postgres()
        else:
            ddl = """
            CREATE TABLE IF NOT EXISTS output_templates (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                format TEXT NOT NULL,
                body TEXT NOT NULL,
                description TEXT,
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_output_templates_user ON output_templates(user_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_output_templates_user_name ON output_templates(user_id, name);

            CREATE TABLE IF NOT EXISTS reading_highlights (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                item_id INTEGER NOT NULL,
                quote TEXT NOT NULL,
                start_offset INTEGER,
                end_offset INTEGER,
                color TEXT,
                note TEXT,
                created_at TEXT NOT NULL,
                anchor_strategy TEXT NOT NULL DEFAULT 'fuzzy_quote',
                content_hash_ref TEXT,
                context_before TEXT,
                context_after TEXT,
                state TEXT NOT NULL DEFAULT 'active'
            );
            CREATE INDEX IF NOT EXISTS idx_highlights_user_item ON reading_highlights(user_id, item_id);

            CREATE TABLE IF NOT EXISTS outputs (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                job_id INTEGER,
                run_id INTEGER,
                type TEXT NOT NULL,
                title TEXT NOT NULL,
                format TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                metadata_json TEXT,
                workspace_tag TEXT,
                created_at TEXT NOT NULL,
                media_item_id INTEGER,
                chatbook_path TEXT,
                idempotency_key TEXT,
                deleted INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT,
                retention_until TEXT,
                purge_state TEXT,
                purge_keep_identity TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_outputs_user ON outputs(user_id);
            CREATE INDEX IF NOT EXISTS idx_outputs_run ON outputs(run_id);
            -- NOTE: workspace_tag/deleted indexes are created after backfill to avoid schema init failures

            CREATE TABLE IF NOT EXISTS reading_digest_schedules (
                id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                name TEXT,
                cron TEXT NOT NULL,
                timezone TEXT,
                enabled INTEGER NOT NULL DEFAULT 1,
                require_online INTEGER NOT NULL DEFAULT 0,
                filters_json TEXT NOT NULL DEFAULT '{}',
                template_id INTEGER,
                template_name TEXT,
                format TEXT NOT NULL DEFAULT 'md',
                retention_days INTEGER,
                last_run_at TEXT,
                next_run_at TEXT,
                last_status TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reading_digest_user ON reading_digest_schedules(user_id);
            CREATE INDEX IF NOT EXISTS idx_reading_digest_tenant ON reading_digest_schedules(tenant_id);

            CREATE TABLE IF NOT EXISTS reminder_tasks (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                title TEXT NOT NULL,
                body TEXT,
                link_type TEXT,
                link_id TEXT,
                link_url TEXT,
                schedule_kind TEXT NOT NULL,
                run_at TEXT,
                cron TEXT,
                timezone TEXT,
                enabled INTEGER NOT NULL DEFAULT 1,
                last_run_at TEXT,
                next_run_at TEXT,
                last_status TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_reminder_tasks_user ON reminder_tasks(user_id);
            CREATE INDEX IF NOT EXISTS idx_reminder_tasks_user_enabled ON reminder_tasks(user_id, enabled);

            CREATE TABLE IF NOT EXISTS reminder_task_runs (
                id INTEGER PRIMARY KEY,
                task_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                scheduled_for TEXT,
                job_id TEXT,
                run_slot_utc TEXT NOT NULL,
                run_slot_key TEXT NOT NULL,
                status TEXT NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL,
                started_at TEXT,
                completed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_reminder_task_runs_task_id ON reminder_task_runs(task_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_reminder_task_runs_slot ON reminder_task_runs(task_id, run_slot_key);

            CREATE TABLE IF NOT EXISTS user_notifications (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                severity TEXT NOT NULL,
                source_task_id TEXT,
                source_task_run_id INTEGER,
                source_job_id TEXT,
                source_domain TEXT,
                source_job_type TEXT,
                link_type TEXT,
                link_id TEXT,
                link_url TEXT,
                dedupe_key TEXT,
                retention_until TEXT,
                archived_at TEXT,
                created_at TEXT NOT NULL,
                read_at TEXT,
                dismissed_at TEXT,
                snooze_task_id TEXT,
                delivery_status TEXT NOT NULL DEFAULT 'pending',
                delivered_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_user_notifications_user_created ON user_notifications(user_id, created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_user_notifications_user_unread ON user_notifications(user_id, read_at);
            CREATE INDEX IF NOT EXISTS idx_user_notifications_user_link ON user_notifications(user_id, link_type, link_id) WHERE link_id IS NOT NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS ux_user_notifications_user_dedupe ON user_notifications(user_id, dedupe_key);
            CREATE TABLE IF NOT EXISTS notification_preferences (
                user_id TEXT PRIMARY KEY,
                reminder_enabled INTEGER NOT NULL DEFAULT 1,
                job_completed_enabled INTEGER NOT NULL DEFAULT 1,
                job_failed_enabled INTEGER NOT NULL DEFAULT 1,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS notification_bridge_state (
                consumer_name TEXT PRIMARY KEY,
                last_event_id INTEGER,
                lease_owner_id TEXT,
                lease_expires_at TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS file_artifacts (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                file_type TEXT NOT NULL,
                title TEXT NOT NULL,
                structured_json TEXT NOT NULL,
                validation_json TEXT NOT NULL,
                export_status TEXT NOT NULL DEFAULT 'none',
                export_format TEXT,
                export_storage_path TEXT,
                export_bytes INTEGER,
                export_content_type TEXT,
                export_job_id TEXT,
                export_expires_at TEXT,
                export_consumed_at TEXT,
                export_generation TEXT NOT NULL DEFAULT '',
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                deleted INTEGER NOT NULL DEFAULT 0,
                deleted_at TEXT,
                retention_until TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_file_artifacts_user ON file_artifacts(user_id);
            CREATE INDEX IF NOT EXISTS idx_file_artifacts_user_type ON file_artifacts(user_id, file_type);
            CREATE INDEX IF NOT EXISTS idx_file_artifacts_created ON file_artifacts(created_at DESC);

            CREATE TABLE IF NOT EXISTS file_artifact_export_cleanup (
                user_id TEXT NOT NULL,
                storage_path TEXT NOT NULL,
                file_id BIGINT NOT NULL,
                generation TEXT NOT NULL,
                expected_expires_at TEXT,
                due_at TEXT NOT NULL,
                PRIMARY KEY (user_id, storage_path)
            );

            """ + _AUDIOBOOK_PROJECT_DDL.format(key="INTEGER") + """
            CREATE TABLE IF NOT EXISTS audiobook_chapters (
                id INTEGER PRIMARY KEY,
                project_id INTEGER NOT NULL,
                chapter_index INTEGER NOT NULL,
                title TEXT,
                start_offset INTEGER,
                end_offset INTEGER,
                voice_profile_id TEXT,
                speed REAL,
                metadata_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_audiobook_chapters_project ON audiobook_chapters(project_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_audiobook_chapters_project_index ON audiobook_chapters(project_id, chapter_index);

            CREATE TABLE IF NOT EXISTS audiobook_artifacts (
                id INTEGER PRIMARY KEY,
                project_id INTEGER NOT NULL,
                artifact_type TEXT NOT NULL,
                format TEXT NOT NULL,
                output_id INTEGER NOT NULL,
                metadata_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_audiobook_artifacts_project ON audiobook_artifacts(project_id);
            CREATE INDEX IF NOT EXISTS idx_audiobook_artifacts_output ON audiobook_artifacts(output_id);

            CREATE TABLE IF NOT EXISTS audiobook_voice_profiles (
                profile_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                default_voice TEXT NOT NULL,
                default_speed REAL NOT NULL,
                chapter_overrides_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audiobook_voice_profiles_user ON audiobook_voice_profiles(user_id);

            CREATE TABLE IF NOT EXISTS audiobook_output_usage (
                user_id TEXT PRIMARY KEY,
                used_bytes INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            """ + self._audio_studio_ddl_sqlite()
        try:
            backend = self.backend
            if backend.backend_type == BackendType.POSTGRESQL:
                with backend.transaction() as conn:
                    backend.create_tables(ddl + FILE_EXPORT_HANDOFF_SCHEMA + FILE_EXPORT_HANDOFF_PG_ACCESS, connection=conn)
                    _validate_file_export_access(backend, connection=conn)
            else:
                backend.create_tables(ddl + FILE_EXPORT_HANDOFF_SCHEMA)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(error_type=type(e).__name__[:80]).error("Collections schema init failed")
            raise
        output_template_columns = self._table_columns("output_templates")
        output_columns = self._table_columns("outputs")
        digest_columns = self._table_columns("reading_digest_schedules")
        file_artifact_columns = self._table_columns("file_artifacts")
        # Backfill columns for existing tables
        if "metadata_json" not in output_template_columns:
            try:
                # Attempt to add metadata_json if missing
                self.backend.execute("ALTER TABLE output_templates ADD COLUMN metadata_json TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: output_templates.metadata_json already exists or skipped")
                else:
                    raise
        # Outputs table backfills
        if "deleted" not in output_columns:
            try:
                deleted_type = "BOOLEAN" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
                deleted_default = "FALSE" if self.backend.backend_type == BackendType.POSTGRESQL else "0"
                self.backend.execute(
                    f"ALTER TABLE outputs ADD COLUMN deleted {deleted_type} NOT NULL DEFAULT {deleted_default}",
                    (),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: outputs.deleted already exists or skipped")
                else:
                    raise
        if "deleted_at" not in output_columns:
            try:
                self.backend.execute("ALTER TABLE outputs ADD COLUMN deleted_at TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: outputs.deleted_at already exists or skipped")
                else:
                    raise
        if "retention_until" not in output_columns:
            try:
                self.backend.execute("ALTER TABLE outputs ADD COLUMN retention_until TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: outputs.retention_until already exists or skipped")
                else:
                    raise
        for column in ("purge_state", "purge_keep_identity"):
            if column not in output_columns:
                try:
                    self.backend.execute(f"ALTER TABLE outputs ADD COLUMN {column} TEXT")  # nosec B608: fixed columns
                except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                    if not _is_backfill_noop_error(exc):
                        raise
        self.backend.execute(
            "CREATE INDEX IF NOT EXISTS idx_outputs_pending_purge ON outputs(user_id, id) WHERE purge_state IS NOT NULL"
        )
        if "workspace_tag" not in output_columns:
            try:
                self.backend.execute("ALTER TABLE outputs ADD COLUMN workspace_tag TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: outputs.workspace_tag already exists or skipped")
                else:
                    raise
        if "idempotency_key" not in output_columns:
            try:
                self.backend.execute("ALTER TABLE outputs ADD COLUMN idempotency_key TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: outputs.idempotency_key already exists or skipped")
                else:
                    raise
        ensure_output_versions(self.backend)
        self._ensure_output_idempotency_index()
        ensure_render_removals(self.backend)
        ensure_pending_index(self.backend)
        try:
            self.backend.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_outputs_user_title_format ON outputs(user_id, title, format) WHERE deleted = 0", ())
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            if _is_backfill_noop_error(exc):
                logger.debug("collections backfill: outputs unique index already exists or skipped")
            else:
                raise
        try:
            self.backend.execute("CREATE INDEX IF NOT EXISTS idx_outputs_workspace_tag ON outputs(workspace_tag)", ())
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            if _is_backfill_noop_error(exc):
                logger.debug("collections backfill: outputs workspace_tag index already exists or skipped")
            else:
                raise
        # Reading digest schedule backfills
        if "enabled" not in digest_columns:
            try:
                enabled_type = "BOOLEAN" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
                enabled_default = "TRUE" if self.backend.backend_type == BackendType.POSTGRESQL else "1"
                self.backend.execute(
                    f"ALTER TABLE reading_digest_schedules ADD COLUMN enabled {enabled_type} NOT NULL DEFAULT {enabled_default}",
                    (),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.enabled already exists or skipped")
                else:
                    raise
        if "require_online" not in digest_columns:
            try:
                online_type = "BOOLEAN" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
                online_default = "FALSE" if self.backend.backend_type == BackendType.POSTGRESQL else "0"
                self.backend.execute(
                    f"ALTER TABLE reading_digest_schedules ADD COLUMN require_online {online_type} NOT NULL DEFAULT {online_default}",
                    (),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.require_online already exists or skipped")
                else:
                    raise
        if "filters_json" not in digest_columns:
            try:
                self.backend.execute("ALTER TABLE reading_digest_schedules ADD COLUMN filters_json TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.filters_json already exists or skipped")
                else:
                    raise
        if "template_id" not in digest_columns:
            try:
                template_id_type = "BIGINT" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
                self.backend.execute(f"ALTER TABLE reading_digest_schedules ADD COLUMN template_id {template_id_type}", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.template_id already exists or skipped")
                else:
                    raise
        if "template_name" not in digest_columns:
            try:
                self.backend.execute("ALTER TABLE reading_digest_schedules ADD COLUMN template_name TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.template_name already exists or skipped")
                else:
                    raise
        if "format" not in digest_columns:
            try:
                self.backend.execute("ALTER TABLE reading_digest_schedules ADD COLUMN format TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.format already exists or skipped")
                else:
                    raise
        if "retention_days" not in digest_columns:
            try:
                self.backend.execute("ALTER TABLE reading_digest_schedules ADD COLUMN retention_days INTEGER", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.retention_days already exists or skipped")
                else:
                    raise
        if "last_run_at" not in digest_columns:
            try:
                self.backend.execute("ALTER TABLE reading_digest_schedules ADD COLUMN last_run_at TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.last_run_at already exists or skipped")
                else:
                    raise
        if "next_run_at" not in digest_columns:
            try:
                self.backend.execute("ALTER TABLE reading_digest_schedules ADD COLUMN next_run_at TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.next_run_at already exists or skipped")
                else:
                    raise
        if "last_status" not in digest_columns:
            try:
                self.backend.execute("ALTER TABLE reading_digest_schedules ADD COLUMN last_status TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: reading_digest_schedules.last_status already exists or skipped")
                else:
                    raise
        # File artifacts backfills
        if "deleted" not in file_artifact_columns:
            try:
                deleted_type = "BOOLEAN" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
                deleted_default = "FALSE" if self.backend.backend_type == BackendType.POSTGRESQL else "0"
                self.backend.execute(
                    f"ALTER TABLE file_artifacts ADD COLUMN deleted {deleted_type} NOT NULL DEFAULT {deleted_default}",
                    (),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.deleted already exists or skipped")
                else:
                    raise
        if "deleted_at" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN deleted_at TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.deleted_at already exists or skipped")
                else:
                    raise
        if "retention_until" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN retention_until TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.retention_until already exists or skipped")
                else:
                    raise
        if "export_status" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_status TEXT NOT NULL DEFAULT 'none'", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_status already exists or skipped")
                else:
                    raise
        if "export_generation" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_generation TEXT NOT NULL DEFAULT ''")
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if not _is_backfill_noop_error(exc):
                    raise
        if "export_format" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_format TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_format already exists or skipped")
                else:
                    raise
        if "export_storage_path" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_storage_path TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_storage_path already exists or skipped")
                else:
                    raise
        if "export_bytes" not in file_artifact_columns:
            try:
                export_bytes_type = "BIGINT" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
                self.backend.execute(f"ALTER TABLE file_artifacts ADD COLUMN export_bytes {export_bytes_type}", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_bytes already exists or skipped")
                else:
                    raise
        if "export_content_type" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_content_type TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_content_type already exists or skipped")
                else:
                    raise
        if "export_job_id" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_job_id TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_job_id already exists or skipped")
                else:
                    raise
        if "export_expires_at" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_expires_at TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_expires_at already exists or skipped")
                else:
                    raise
        if "export_consumed_at" not in file_artifact_columns:
            try:
                self.backend.execute("ALTER TABLE file_artifacts ADD COLUMN export_consumed_at TEXT", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: file_artifacts.export_consumed_at already exists or skipped")
                else:
                    raise
        self._ensure_audiobook_identity_columns()
        # Collections layer tables
        fts_available = self.backend.backend_type == BackendType.SQLITE
        try:
            _create_collection_content_tables(self.backend)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as e:
            logger.bind(error_type=type(e).__name__[:80]).error(
                "Collections content_items schema init failed"
            )
            raise
        content_columns = self._table_columns("content_items")
        if fts_available:
            try:
                self.backend.create_tables(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS content_items_fts USING fts5(
                        title,
                        summary,
                        metadata,
                        content=''
                    );
                    """
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as e:
                logger.debug(f"Collections FTS unavailable: {e}")
                fts_available = False
        # Use the same ID width as a newly created content table on each backend.
        id_type = "BIGINT" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
        _backfill_columns: dict[str, str] = {
            "origin_type": "TEXT",
            "origin_id": id_type,
            "job_id": id_type,
            "run_id": id_type,
            "source_id": id_type,
            "read_at": "TEXT",
            "notes": "TEXT",
        }
        for column, col_type in _backfill_columns.items():
            if column in content_columns:
                continue
            try:
                self.backend.execute(f"ALTER TABLE content_items ADD COLUMN {column} {col_type}", ())
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: content_items.{} already exists or skipped", column)
                else:
                    raise
        # Older tables can predate these columns. Build the same indexes for fresh and upgraded installs.
        self.backend.create_tables(
            "\n".join(
                f"CREATE INDEX IF NOT EXISTS {name} ON {table}({column});"
                for name, (table, column) in _COLLECTIONS_MIGRATED_INDEXES.items()
            )
        )
        ensure_collection_reader_schema(self.backend)
        # Backfill user_notifications columns
        notif_columns: set[str] = set()
        if self.backend.table_exists("user_notifications"):
            with contextlib.suppress(*_COLLECTIONS_NONCRITICAL_EXCEPTIONS):
                notif_columns = self._table_columns("user_notifications")
        if notif_columns and "delivery_status" not in notif_columns:
            try:
                self.backend.execute(
                    "ALTER TABLE user_notifications ADD COLUMN delivery_status TEXT NOT NULL DEFAULT 'pending'",
                    (),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: user_notifications.delivery_status already exists or skipped")
                else:
                    raise
        if notif_columns and "delivered_at" not in notif_columns:
            try:
                self.backend.execute(
                    "ALTER TABLE user_notifications ADD COLUMN delivered_at TEXT",
                    (),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: user_notifications.delivered_at already exists or skipped")
                else:
                    raise
        if notif_columns and "snooze_task_id" not in notif_columns:
            try:
                self.backend.execute(
                    "ALTER TABLE user_notifications ADD COLUMN snooze_task_id TEXT",
                    (),
                )
                notif_columns.add("snooze_task_id")
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: user_notifications.snooze_task_id already exists or skipped")
                    notif_columns.add("snooze_task_id")
                else:
                    raise
        if notif_columns and "snooze_task_id" in notif_columns:
            try:
                self.backend.execute(
                    "CREATE INDEX IF NOT EXISTS idx_user_notifications_user_snooze "
                    "ON user_notifications(user_id, snooze_task_id, created_at DESC)",
                    (),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                if _is_backfill_noop_error(exc):
                    logger.debug("collections backfill: user_notifications snooze index already exists or skipped")
                else:
                    raise

        self._fts_available = fts_available
        self._refresh_fts_capabilities()

    def _refresh_fts_capabilities(self) -> None:
        """Refresh FTS behavior flags based on the concrete virtual table definition."""
        self._fts_supports_direct_delete = True
        if not self._fts_available:
            return
        if self.backend.backend_type != BackendType.SQLITE:
            return
        try:
            row = self.backend.execute(
                """
                SELECT sql
                FROM sqlite_master
                WHERE name = 'content_items_fts'
                LIMIT 1
                """,
                (),
            ).first
            self._set_sqlite_fts_capabilities((row or {}).get("sql"))
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("collections: failed to inspect content_items_fts capabilities: {}", exc)

    def _set_sqlite_fts_capabilities(self, ddl: str | None) -> None:
        self._fts_available = bool(ddl)
        definition = "".join((ddl or "").lower().split())
        contentless = "content=''" in definition or 'content=""' in definition
        self._fts_supports_direct_delete = not contentless or "contentless_delete=1" in definition

    @staticmethod
    def _build_content_fts_metadata_text(
        *,
        notes: str | None,
        tags: Iterable[str] | None,
        metadata_json: str | None,
    ) -> str:
        metadata_text = metadata_json or ""
        if notes:
            metadata_text = f"{metadata_text}\n{notes}" if metadata_text else notes
        if tags:
            tag_text = " ".join([str(tag).strip() for tag in tags if tag])
            if tag_text:
                metadata_text = f"{metadata_text}\n{tag_text}" if metadata_text else tag_text
        return metadata_text

    def _seed_watchlists_output_templates(self) -> None:
        seed_setting = settings.get("WATCHLISTS_SEED_OUTPUT_TEMPLATES")
        if seed_setting is None:
            seed_setting = os.getenv("WATCHLISTS_SEED_OUTPUT_TEMPLATES")
        if not self._coerce_bool_setting(seed_setting, True):
            return

        try:
            source = template_store.collections_seed_source()
            local = source == "watchlists_templates"
            summaries = template_store.list_templates() if local else template_store.published_templates()
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug("collections: failed to list watchlists templates: {}", exc)
            return

        if not summaries:
            return

        seen: set[str] = set()
        for summary in summaries:
            name = summary.name
            if name in seen:
                continue
            seen.add(name)
            try:
                record = template_store.load_template(name) if local else summary
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("collections: failed to load watchlists template {}: {}", name, exc)
                continue
            fmt = record.format.lower()
            type_ = self._infer_output_template_type(record.name, fmt)
            seeded_hash = self._seeded_template_hash(record.content, record.description, fmt, type_)
            desired_meta = {
                "seeded_from": source,
                "seeded_hash": seeded_hash,
                "seeded_mtime": record.updated_at,
            }
            metadata_json = json.dumps(desired_meta, ensure_ascii=False)

            try:
                current = self.get_output_template_by_name(name)
            except KeyError:
                try:
                    self.create_output_template(
                        name=record.name, type_=type_, format_=fmt, body=record.content,
                        description=record.description, is_default=False, metadata_json=metadata_json,
                    )
                    continue
                except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                    # A concurrent seed or owner INSERT may have won the unique name.
                    try:
                        current = self.get_output_template_by_name(name)
                    except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
                        logger.debug("collections: failed to seed watchlists template {}: {}", name, type(exc).__name__)
                        continue
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("collections: failed to look up watchlists template {}: {}", name, type(exc).__name__)
                continue

            current_meta: dict[str, Any] = {}
            if current.metadata_json:
                try:
                    current_meta = json.loads(current.metadata_json)
                except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
                    current_meta = {}

            if not isinstance(current_meta, dict) or current_meta.get("seeded_from") != source:
                continue
            if current_meta.get("seeded_locked"):
                continue

            current_seed_hash = current_meta.get("seeded_hash")
            if not current_seed_hash:
                continue

            current_row_hash = self._seeded_template_hash(
                current.body,
                current.description,
                current.format,
                current.type,
            )
            if current_row_hash and current_seed_hash != current_row_hash:
                continue

            if (
                current_seed_hash == seeded_hash
                and current_meta.get("seeded_mtime") == record.updated_at
            ):
                continue

            current_meta.update(desired_meta)
            try:
                # A user may edit or lock a template after we read it. Match
                # the seed inputs as well as its revision before publishing.
                self.backend.execute(
                    "UPDATE output_templates SET body = ?, description = ?, format = ?, type = ?, "
                    "metadata_json = ?, updated_at = ? WHERE id = ? AND user_id = ? AND name = ? AND updated_at = ? "
                    "AND body = ? AND format = ? AND type = ? AND metadata_json = ? "
                    "AND COALESCE(description, '') = ? AND (description IS NULL) = ?",
                    (
                        record.content, record.description, fmt, type_, json.dumps(current_meta, ensure_ascii=False),
                        _utcnow_iso(), current.id, self.user_id, name, current.updated_at, current.body,
                        current.format, current.type, current.metadata_json, current.description or "",
                        current.description is None,
                    ),
                )
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("collections: failed to refresh watchlists template {}: {}", name, type(exc).__name__)

    # ------------------------
    # Collections Tags helpers
    # ------------------------
    @staticmethod
    def _infer_output_template_type(name: str, fmt: str) -> str:
        if fmt == "html":
            return "newsletter_html"
        lowered = name.lower()
        if "mece" in lowered:
            return "mece_markdown"
        if "newsletter" in lowered:
            return "newsletter_markdown"
        return "briefing_markdown"

    @staticmethod
    def _domain_from_url(url: str | None) -> str | None:
        if not url:
            return None
        try:
            parsed = urlparse(url)
            return parsed.hostname
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
            return None

    @staticmethod
    def _fts_query_string(query: str) -> str:
        """Build a simple FTS query string with prefix matches."""
        tokens = re.findall(r"\w+", query, flags=re.UNICODE)
        if not tokens:
            return ""
        return " AND ".join(f'"{token}"*' for token in tokens)

    @staticmethod
    def _fts_query_candidates(query: str) -> list[str]:
        """Generate one parser-safe natural-language FTS query."""
        raw = (query or "").strip()
        if not raw:
            return []
        sanitized = CollectionsDatabase._fts_query_string(raw)
        return [sanitized] if sanitized else []

    @staticmethod
    def _is_unique_violation(exc: Exception) -> bool:
        msg = str(exc).lower()
        return "unique constraint failed" in msg or "duplicate key value violates unique constraint" in msg

    @staticmethod
    def _is_fts_query_error(exc: Exception) -> bool:
        """Detect common FTS query errors for fallback handling."""
        msg = str(exc).lower()
        return (
            "fts" in msg
            or "fts5" in msg
            or ("match" in msg and "content_items_fts" in msg)
            or "malformed match expression" in msg
        )

    def ensure_collection_tag_ids(self, names: Iterable[str], *, connection: Any | None = None) -> list[int]:
        """Return this owner's tag ids for ``names``, matched by identity; new tags keep their casing."""
        return ensure_tag_ids(self.backend, COLLECTION_TAGS, self.user_id, names, connection=connection)

    def _insert_item_tags(
        self,
        item_id: int,
        tag_ids: Iterable[int],
        *,
        connection: Any | None = None,
    ) -> None:
        resolved = list(dict.fromkeys(tag_ids or []))
        if not resolved:
            return
        for chunk_start in range(0, len(resolved), 400):
            chunk = resolved[chunk_start:chunk_start + 400]
            values_sql = ",".join("(?, ?)" for _ in chunk)
            self.backend.execute(
                f"INSERT INTO content_item_tags (item_id, tag_id) VALUES {values_sql} ON CONFLICT (item_id, tag_id) DO NOTHING",  # nosec B608 - placeholders only; values bound
                tuple(param for tag_id in chunk for param in (item_id, tag_id)),
                connection=connection,
            )

    def _replace_item_tags(
        self,
        item_id: int,
        tag_ids: Iterable[int],
        *,
        connection: Any | None = None,
    ) -> None:
        self.backend.execute(
            "DELETE FROM content_item_tags WHERE item_id = ?",
            (item_id,),
            connection=connection,
        )
        self._insert_item_tags(item_id, tag_ids, connection=connection)

    def _apply_item_tags(
        self, conn: Any, item_id: int, names: Iterable[str], action: Literal["add_tags", "remove_tags", "replace_tags"]
    ) -> None:
        if action == "remove_tags":
            matches = match_tag_ids(self.backend, COLLECTION_TAGS, self.user_id, names, all_matches=True, connection=conn)
            if matches:
                self.backend.execute_many(
                    "DELETE FROM content_item_tags WHERE item_id = ? AND tag_id = ?",
                    [(item_id, tag_id) for matched in matches.values() for tag_id in matched],
                    connection=conn,
                )
            return
        if action not in {"add_tags", "replace_tags"}:
            raise ValueError("unsupported_item_tag_action")
        display = dedupe_keywords(names)
        if self.backend.backend_type == BackendType.POSTGRESQL and len(display) > 1:
            # Separate items can introduce the same tags in opposite orders. Acquire
            # vocabulary keys in index order, retaining first spelling within each SQL fold.
            ordered = self.backend.execute(
                "SELECT name FROM unnest(CAST(? AS TEXT[])) WITH ORDINALITY AS requested(name, pos) "
                "ORDER BY LOWER(name), pos",
                (display,),
                connection=conn,
            ).rows
            display = [row["name"] for row in ordered]
        tag_ids = ensure_tag_ids(self.backend, COLLECTION_TAGS, self.user_id, display, connection=conn)
        if action == "replace_tags":
            self._replace_item_tags(item_id, tag_ids, connection=conn)
        else:
            self._insert_item_tags(item_id, tag_ids, connection=conn)

    def _fetch_tags_for_item_ids(
        self,
        item_ids: Iterable[int],
        *,
        connection: Any | None = None,
    ) -> dict[int, list[str]]:
        ids = [int(i) for i in set(item_ids or []) if i is not None]
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.backend.execute(
            """
            SELECT cit.item_id AS item_id, ct.name AS name
            FROM content_item_tags cit
            JOIN collection_tags ct ON ct.id = cit.tag_id
            WHERE ct.user_id=? AND cit.item_id IN ({placeholders})
            """.format_map(locals()),  # nosec B608
            (self.user_id, *ids),
            connection=connection,
        ).rows
        mapping: dict[int, list[str]] = {item_id: [] for item_id in ids}
        for row in rows:
            item_id = int(row.get("item_id"))
            name = str(row.get("name"))
            mapping.setdefault(item_id, []).append(name)
        for tag_list in mapping.values():
            tag_list.sort(key=normalize_keyword_identity)
        return mapping

    def _update_content_fts_entry(
        self,
        item_id: int,
        *,
        title: str | None,
        summary: str | None,
        notes: str | None,
        tags: list[str] | None,
        metadata_json: str | None,
        previous_title: str | None = None,
        previous_summary: str | None = None,
        previous_notes: str | None = None,
        previous_tags: list[str] | None = None,
        previous_metadata_json: str | None = None,
        has_previous_entry: bool = False,
        connection: Any | None = None,
    ) -> None:
        if not self._fts_available:
            return
        metadata_text = self._build_content_fts_metadata_text(
            notes=notes,
            tags=tags,
            metadata_json=metadata_json,
        )
        had_previous = has_previous_entry or any(
            value is not None for value in (previous_title, previous_summary, previous_notes, previous_metadata_json)
        ) or bool(previous_tags)

        if had_previous:
            previous_metadata_text = self._build_content_fts_metadata_text(
                notes=previous_notes,
                tags=previous_tags,
                metadata_json=previous_metadata_json,
            )
            if self._fts_supports_direct_delete:
                self.backend.execute(
                    "DELETE FROM content_items_fts WHERE rowid = ?",
                    (item_id,),
                    connection=connection,
                )
            else:
                # Contentless FTS5 tables require the special delete command with the old indexed values.
                self.backend.execute(
                    """
                    INSERT INTO content_items_fts(content_items_fts, rowid, title, summary, metadata)
                    VALUES('delete', ?, ?, ?, ?)
                    """,
                    (item_id, previous_title or "", previous_summary or "", previous_metadata_text),
                    connection=connection,
                )
        self.backend.execute(
            "INSERT INTO content_items_fts(rowid, title, summary, metadata) VALUES (?, ?, ?, ?)",
            (item_id, title or "", summary or "", metadata_text),
            connection=connection,
        )

    def _delete_content_fts_entry(
        self,
        item_id: int,
        *,
        title: str | None = None,
        summary: str | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
        metadata_json: str | None = None,
        connection: Any = None,
    ) -> None:
        if not self._fts_available:
            return
        try:
            if self._fts_supports_direct_delete:
                self.backend.execute(
                    "DELETE FROM content_items_fts WHERE rowid = ?",
                    (item_id,),
                    connection=connection,
                )
                return

            # Contentless FTS5 delete needs the original indexed values.
            metadata_text = self._build_content_fts_metadata_text(
                notes=notes,
                tags=tags,
                metadata_json=metadata_json,
            )
            self.backend.execute(
                """
                INSERT INTO content_items_fts(content_items_fts, rowid, title, summary, metadata)
                VALUES('delete', ?, ?, ?, ?)
                """,
                (item_id, title or "", summary or "", metadata_text),
                connection=connection,
            )
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"Collections FTS delete failed for item {item_id}: {exc}")

    def _row_to_content_item(
        self,
        row: dict[str, Any],
        tags: list[str] | None = None,
        *,
        is_new: bool = False,
        content_changed: bool = False,
    ) -> ContentItemRow:
        return ContentItemRow(
            id=int(row.get("id")),
            uid=str(row["uid"]),
            read_version=int(row["read_version"]),
            user_id=str(row.get("user_id")),
            origin=str(row.get("origin")),
            origin_type=row.get("origin_type"),
            origin_id=(int(row.get("origin_id")) if row.get("origin_id") is not None else None),
            url=row.get("url"),
            canonical_url=row.get("canonical_url"),
            domain=row.get("domain"),
            title=row.get("title"),
            summary=row.get("summary"),
            notes=row.get("notes"),
            content_hash=row.get("content_hash"),
            word_count=(int(row.get("word_count")) if row.get("word_count") is not None else None),
            published_at=row.get("published_at"),
            status=row.get("status"),
            favorite=bool(row.get("favorite", 0)),
            metadata_json=row.get("metadata_json"),
            media_id=(int(row.get("media_id")) if row.get("media_id") is not None else None),
            job_id=(int(row.get("job_id")) if row.get("job_id") is not None else None),
            run_id=(int(row.get("run_id")) if row.get("run_id") is not None else None),
            source_id=(int(row.get("source_id")) if row.get("source_id") is not None else None),
            read_at=row.get("read_at"),
            created_at=str(row.get("created_at")),
            updated_at=str(row.get("updated_at")),
            tags=tags or [],
            is_new=is_new,
            content_changed=content_changed,
        )

    def mutation_uids(
        self, ids: list[int], *, observed: dict[int, UUID] | None = None, confirmed: bool = False
    ) -> dict[int, UUID]:
        """Reject a legacy ID that also names a different article through its Media ID."""
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        rows = self.backend.execute(
            f"""SELECT id, uid, media_id FROM content_items
                WHERE user_id=? AND (id IN ({marks}) OR media_id IN ({marks}))""",  # nosec B608
            (self.user_id, *ids, *ids),
        ).rows
        requested = set(ids)
        resolved = {row["id"]: UUID(row["uid"]) for row in rows if row["id"] in requested}
        if observed:
            if set(observed) != requested or resolved != observed:
                raise ReaderConflict("stale_collection_article")
        elif not confirmed and any(row["media_id"] in requested and row["media_id"] != row["id"] for row in rows):
            raise ReaderConflict("ambiguous_collection_item")
        return resolved

    def reader_articles(self, uids: tuple[str, ...], *, connection: Any) -> list[dict[str, Any]]:
        """Lock the article identities and provenance used by this reading decision."""
        if not uids:
            return []
        marks = ",".join("?" for _ in uids)
        query = f"""SELECT uid, url, canonical_url, read_version, read_at, filing_version FROM content_items
                    WHERE user_id=? AND uid IN ({marks}) ORDER BY uid"""  # nosec B608
        if self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        return self.backend.execute(query, (self.user_id, *uids), connection=connection).rows

    def apply_article_read(self, uid: str, version: int, is_read: bool, *, connection: Any) -> None:
        """Record even a same-value decision without changing tags, placement or review."""
        now = _utcnow_iso()
        changed = self.backend.execute(
            """UPDATE content_items SET read_version=read_version+1, updated_at=?,
                   read_at=CASE WHEN ? THEN COALESCE(read_at, ?) ELSE NULL END,
                   status=CASE WHEN status IN ('read','unread') THEN 'saved' ELSE status END
               WHERE user_id=? AND uid=? AND read_version=? RETURNING uid""",
            (now, is_read, now, self.user_id, uid, version),
            connection=connection,
        ).scalar
        if changed is None:
            raise ReaderConflict("stale_collection_article")

    def get_content_item(self, item_id: int, *, connection: Any | None = None) -> ContentItemRow:
        if connection is not None:
            return self._read_content_item(item_id, connection)
        with self._read_snapshot() as conn:
            return self._read_content_item(item_id, conn)

    def _read_content_item(self, item_id: int, conn: Any, *, for_update: bool = False) -> ContentItemRow:
        query = "SELECT * FROM content_items WHERE id = ? AND user_id = ?"
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(query, (item_id, self.user_id), connection=conn).first
        if not row:
            raise KeyError("content_item_not_found")
        tags = self._fetch_tags_for_item_ids([item_id], connection=conn)
        return self._row_to_content_item(row, tags.get(item_id, []))

    def _finish_content_item_edit(
        self,
        conn: Any,
        item_id: int,
        previous: ContentItemRow | None,
        tags: Iterable[str] | None,
        action: Literal["add_tags", "remove_tags", "replace_tags"],
    ) -> ContentItemRow:
        if tags is not None:
            self._apply_item_tags(conn, item_id, tags, action)
        row = self._read_content_item(item_id, conn)
        self._update_content_fts_entry(
            item_id,
            title=row.title,
            summary=row.summary,
            notes=row.notes,
            tags=row.tags,
            metadata_json=row.metadata_json,
            previous_title=previous.title if previous else None,
            previous_summary=previous.summary if previous else None,
            previous_notes=previous.notes if previous else None,
            previous_tags=previous.tags if previous else None,
            previous_metadata_json=previous.metadata_json if previous else None,
            has_previous_entry=previous is not None,
            connection=conn,
        )
        reading_bookmark_store.capture_native(self, conn, previous, row)
        reading_bookmark_store.capture_kept_edit(self, conn, previous, row)
        return row

    def get_content_item_by_media_id(self, media_id: int) -> ContentItemRow:
        with self._read_snapshot() as conn:
            row = self.backend.execute(
                """
                SELECT id, uid, user_id, origin, origin_type, origin_id, url, canonical_url, domain,
                       title, summary, notes, content_hash, word_count, published_at, status, favorite,
                       metadata_json, media_id, job_id, run_id, source_id, read_at, read_version, created_at, updated_at
                FROM content_items
                WHERE media_id = ? AND user_id = ?
                """,
                (media_id, self.user_id),
                connection=conn,
            ).first
            if not row:
                raise KeyError("content_item_not_found")
            item_id = int(row.get("id"))
            tags_map = self._fetch_tags_for_item_ids([item_id], connection=conn)
            return self._row_to_content_item(row, tags_map.get(item_id, []))

    def get_content_item_by_url(self, url: str) -> ContentItemRow | None:
        if not url:
            return None
        with self._read_snapshot() as conn:
            row = self.backend.execute(
                """
                SELECT id, uid, user_id, origin, origin_type, origin_id, url, canonical_url, domain,
                       title, summary, notes, content_hash, word_count, published_at, status, favorite,
                       metadata_json, media_id, job_id, run_id, source_id, read_at, read_version, created_at, updated_at
                FROM content_items
                WHERE user_id = ? AND (canonical_url = ? OR url = ?)
                ORDER BY updated_at DESC, id DESC
                LIMIT 1
                """,
                (self.user_id, url, url),
                connection=conn,
            ).first
            if not row:
                return None
            tags_map = self._fetch_tags_for_item_ids([int(row.get("id"))], connection=conn)
            return self._row_to_content_item(row, tags_map.get(int(row.get("id")), []))

    @staticmethod
    def _json_dumps_or_none(value: Any) -> str | None:
        if value is None:
            return None
        return json.dumps(value, ensure_ascii=False)

    @staticmethod
    def _json_loads_dict(raw: str | None) -> dict[str, Any]:
        if not raw:
            return {}
        try:
            payload = json.loads(raw)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
            return {}
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _json_loads_string_list(raw: str | None) -> list[str]:
        if not raw:
            return []
        try:
            payload = json.loads(raw)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
            return []
        if not isinstance(payload, list):
            return []
        return [
            item.strip()
            for item in payload
            if isinstance(item, str) and item.strip()
        ]

    @staticmethod
    def _normalize_string_list(values: Iterable[str] | None) -> list[str]:
        if values is None:
            return []
        normalized: list[str] = []
        seen: set[str] = set()
        for value in values:
            item = str(value).strip()
            if not item or item in seen:
                continue
            seen.add(item)
            normalized.append(item)
        return normalized

    @staticmethod
    def _normalize_collection_status(status: str) -> str:
        normalized = str(status or "").strip()
        if normalized not in CONFERENCE_ITEM_STATUSES:
            raise ValueError("invalid_media_collection_item_status")
        return normalized

    def _row_to_media_collection_item(self, row: dict[str, Any]) -> MediaCollectionItemRow:
        return MediaCollectionItemRow(
            id=int(row.get("id")),
            user_id=str(row.get("user_id")),
            collection_id=int(row.get("collection_id")),
            ordinal=int(row.get("ordinal") or 0),
            source_url=str(row.get("source_url") or ""),
            normalized_source_id=row.get("normalized_source_id"),
            source_kind=row.get("source_kind"),
            title=row.get("title"),
            speaker=row.get("speaker"),
            published_at=row.get("published_at"),
            track=row.get("track"),
            duplicate_status=str(row.get("duplicate_status") or "unknown"),
            status=str(row.get("status") or "planned"),
            media_id=(int(row.get("media_id")) if row.get("media_id") is not None else None),
            content_item_id=(
                int(row.get("content_item_id"))
                if row.get("content_item_id") is not None
                else None
            ),
            latest_job_id=row.get("latest_job_id"),
            latest_run_id=(
                int(row.get("latest_run_id"))
                if row.get("latest_run_id") is not None
                else None
            ),
            idempotency_key=row.get("idempotency_key"),
            retry_count=int(row.get("retry_count") or 0),
            error_summary=row.get("error_summary"),
            warnings=self._json_loads_string_list(row.get("warnings_json")),
            metadata=self._json_loads_dict(row.get("metadata_json")),
            tags=self._json_loads_string_list(row.get("tags_json")),
            created_at=str(row.get("created_at")),
            updated_at=str(row.get("updated_at")),
        )

    def _fetch_media_collection_items(self, collection_id: int, connection: Any = None) -> list[MediaCollectionItemRow]:
        rows = self.backend.execute(
            """
            SELECT id, user_id, collection_id, ordinal, source_url, normalized_source_id,
                   source_kind, title, speaker, published_at, track, duplicate_status,
                   status, media_id, content_item_id, latest_job_id, latest_run_id,
                   idempotency_key, retry_count, error_summary, warnings_json,
                   metadata_json, tags_json, created_at, updated_at
            FROM media_collection_items
            WHERE collection_id = ? AND user_id = ?
            ORDER BY ordinal ASC, id ASC
            """,
            (collection_id, self.user_id),
            connection=connection,
        ).rows
        return [self._row_to_media_collection_item(row) for row in rows]

    def _row_to_media_collection(
        self,
        row: dict[str, Any],
        *,
        include_items: bool = True,
        connection: Any = None,
    ) -> MediaCollectionRow:
        collection_id = int(row.get("id"))
        return MediaCollectionRow(
            id=collection_id,
            user_id=str(row.get("user_id")),
            name=str(row.get("name")),
            kind=str(row.get("kind")),
            description=row.get("description"),
            source_url=row.get("source_url"),
            metadata=self._json_loads_dict(row.get("metadata_json")),
            default_tags=self._json_loads_string_list(row.get("default_tags_json")),
            deleted=bool(row.get("deleted", 0)),
            created_at=str(row.get("created_at")),
            updated_at=str(row.get("updated_at")),
            items=self._fetch_media_collection_items(collection_id, connection) if include_items else [],
        )

    def put_quick_ingest_plan(
        self,
        plan_key: str,
        collection: dict[str, Any],
        items: list[tuple[str, dict[str, Any]]],
    ) -> tuple[int, dict[str, MediaCollectionItemRow]]:
        """Create missing immutable bindings and read each current item in one transaction."""
        with self.transaction() as conn:
            binding = self.backend.execute(
                "INSERT INTO quick_ingest_plans (user_id, plan_key) VALUES (?, ?) "
                "ON CONFLICT (user_id, plan_key) DO UPDATE SET plan_key=excluded.plan_key RETURNING collection_id",
                (self.user_id, plan_key),
                connection=conn,
            ).first
            if binding is None:
                raise DatabaseError("Failed to bind the Quick Ingest plan")
            collection_id = binding["collection_id"]
            if collection_id is None:
                collection_id = self.create_media_collection(**collection, connection=conn).id
                self.backend.execute(
                    "UPDATE quick_ingest_plans SET collection_id=? WHERE user_id=? AND plan_key=?",
                    (collection_id, self.user_id, plan_key),
                    connection=conn,
                )
            else:
                self.get_media_collection(collection_id, connection=conn, include_items=False)
            result = {}
            for key, fields in items:
                previous = self._read_quick_ingest_source(plan_key, key, connection=conn)
                if previous:
                    result[key] = previous
                    continue
                # A previously edited row can now occupy a playlist's original ordinal.
                ordinal = fields.get("ordinal")
                if (
                    ordinal
                    and self.backend.execute(
                        "SELECT id FROM media_collection_items WHERE user_id=? AND collection_id=? AND ordinal=?",
                        (self.user_id, collection_id, ordinal),
                        connection=conn,
                    ).first
                ):
                    fields = {**fields, "ordinal": None}
                attempt_key = "quick-ingest-" + uuid4().hex
                row = self.add_media_collection_item(
                    **{**fields, "idempotency_key": attempt_key},
                    collection_id=collection_id,
                    connection=conn,
                )
                self.backend.execute(
                    "INSERT INTO quick_ingest_plan_sources (user_id, plan_key, source_key, item_id, attempt_key) VALUES (?, ?, ?, ?, ?)",
                    (self.user_id, plan_key, key, row.id, attempt_key),
                    connection=conn,
                )
                self._record_quick_ingest_attempt(conn, row.id, 0, attempt_key)
                result[key] = self._project_plan_state(row, "unclaimed")
            return int(collection_id), result

    @staticmethod
    def _project_plan_state(row: MediaCollectionItemRow, state: str) -> MediaCollectionItemRow:
        terminal = row.status in {"completed", "skipped_existing", "failed", "cancelled", "submit_failed"}
        row.dispatch_state = (
            "settled" if terminal or row.media_id is not None or row.content_item_id is not None else state
        )
        return row

    def _record_quick_ingest_attempt(self, conn: Any, item_id: int, retry_count: int, key: str) -> None:
        """Keep each owner's Jobs key bound to exactly one historical source attempt."""
        result = self.backend.execute(
            "INSERT INTO quick_ingest_plan_attempts (user_id, item_id, retry_count, attempt_key) "
            "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (self.user_id, item_id, retry_count, key),
            connection=conn,
        )
        if not result.rowcount:
            raise QuickIngestPlanConflict("This processing key already belongs to a source attempt.")

    def _locked_quick_ingest_source(
        self,
        conn: Any,
        plan_key: str,
        source_key: str,
    ) -> tuple[dict[str, Any], MediaCollectionItemRow]:
        binding = self.backend.execute(
            "UPDATE quick_ingest_plan_sources SET claimed_attempt=claimed_attempt WHERE user_id=? AND plan_key=? "
            "AND source_key=? RETURNING item_id, claimed_attempt, attempt_key, dispatch_state",
            (self.user_id, plan_key, source_key),
            connection=conn,
        ).first
        if binding is None:
            raise KeyError("quick_ingest_plan_source_not_found")
        # Synchronize generic item updates and worker completion with the source ledger.
        if self.backend.backend_type == BackendType.POSTGRESQL:
            self.backend.execute(
                "SELECT id FROM media_collection_items WHERE user_id=? AND id=? FOR UPDATE",
                (self.user_id, binding["item_id"]),
                connection=conn,
            )
        row = self.get_media_collection_item(binding["item_id"], connection=conn)
        self.get_media_collection(row.collection_id, connection=conn, include_items=False)
        return binding, self._project_plan_state(row, binding["dispatch_state"])

    def _read_quick_ingest_source(
        self, plan_key: str, source_key: str, *, connection: Any = None,
    ) -> MediaCollectionItemRow | None:
        row = self.backend.execute(
            """SELECT item.*, source.dispatch_state
               FROM quick_ingest_plan_sources source
               JOIN media_collection_items item ON item.user_id=source.user_id AND item.id=source.item_id
               JOIN media_collections parent ON parent.user_id=source.user_id AND parent.id=item.collection_id
               WHERE source.user_id=? AND source.plan_key=? AND source.source_key=? AND NOT parent.deleted""",
            (self.user_id, plan_key, source_key), connection=connection,
        ).first
        return self._project_plan_state(self._row_to_media_collection_item(row), row["dispatch_state"]) if row else None

    def get_quick_ingest_source(self, plan_key: str, source_key: str) -> MediaCollectionItemRow:
        """Inspect an existing owner-bound source without writing, locking, or admitting work."""
        row = self._read_quick_ingest_source(plan_key, source_key)
        if row is None:
            raise KeyError("quick_ingest_plan_source_not_found")
        return row

    def claim_quick_ingest_source(
        self,
        plan_key: str,
        source_key: str,
        retry_count: int = 0,
        idempotency_key: str | None = None,
        source_url: str | None = None,
    ) -> tuple[bool, MediaCollectionItemRow]:
        """Admit at most one dispatch for an initial source or a confirmed terminal retry."""
        with self.transaction() as conn:
            binding, row = self._locked_quick_ingest_source(conn, plan_key, source_key)
            if row.media_id is not None or row.content_item_id is not None or binding["claimed_attempt"] >= retry_count:
                return False, row
            if retry_count:
                if (
                    row.status not in {"submit_failed", "failed", "cancelled"}
                    or not idempotency_key
                    or retry_count != row.retry_count + 1
                    or idempotency_key == row.idempotency_key
                ):
                    return False, row
            elif row.status != "planned" or row.latest_job_id is not None or row.retry_count != 0:
                return False, row
            attempt_key = idempotency_key or row.require_plan_attempt_key()
            applied = self.backend.execute(
                "UPDATE media_collection_items SET status='processing', retry_count=?, idempotency_key=?, "
                "source_url=?, latest_job_id=NULL, latest_run_id=NULL, error_summary=NULL, updated_at=? "
                "WHERE user_id=? AND id=? AND status=? AND retry_count=? AND media_id IS NULL AND content_item_id IS NULL",
                (
                    retry_count,
                    attempt_key,
                    source_url or row.source_url,
                    _utcnow_iso(),
                    self.user_id,
                    row.id,
                    row.status,
                    row.retry_count,
                ),
                connection=conn,
            )
            if applied.rowcount:
                if retry_count:
                    self._record_quick_ingest_attempt(conn, row.id, retry_count, attempt_key)
                if source_url and row.source_url != source_url:
                    metadata = {
                        k: v
                        for k, v in row.metadata.items()
                        if k not in {"playlist_id", "playlist_title", "duplicate_policy"}
                    }
                    self.backend.execute(
                        "UPDATE media_collection_items SET normalized_source_id=NULL, source_kind=NULL, "
                        "duplicate_status='unknown', metadata_json=? WHERE user_id=? AND id=?",
                        (self._json_dumps_or_none(metadata), self.user_id, row.id),
                        connection=conn,
                    )
                self.backend.execute(
                    "UPDATE quick_ingest_plan_sources SET claimed_attempt=?, attempt_key=?, dispatch_state='reserved' "
                    "WHERE user_id=? AND plan_key=? AND source_key=?",
                    (retry_count, attempt_key, self.user_id, plan_key, source_key),
                    connection=conn,
                )
            return bool(applied.rowcount), self._project_plan_state(
                self.get_media_collection_item(row.id, connection=conn),
                "reserved" if applied.rowcount else binding["dispatch_state"],
            )

    def begin_quick_ingest_dispatch(
        self,
        plan_key: str,
        source_key: str,
        *,
        retry_count: int,
        idempotency_key: str,
        transport: str,
    ) -> tuple[bool, MediaCollectionItemRow]:
        """Consume a reservation at the receiving endpoint before the first provider call."""
        if transport not in {"jobs", "web", "add"}:
            raise ValueError("Unknown Quick Ingest transport")
        with self.transaction() as conn:
            binding, row = self._locked_quick_ingest_source(conn, plan_key, source_key)
            required_state = "fallback_ready" if transport == "add" else "reserved"
            if (
                row.dispatch_state != required_state
                or binding["claimed_attempt"] != retry_count
                or binding["attempt_key"] != idempotency_key
                or row.latest_job_id is not None
            ):
                return False, row
            self.backend.execute(
                "UPDATE quick_ingest_plan_sources SET dispatch_state=? WHERE user_id=? AND plan_key=? AND source_key=?",
                (transport, self.user_id, plan_key, source_key),
                connection=conn,
            )
            return True, self._project_plan_state(row, transport)

    def finish_quick_ingest_dispatch(
        self,
        plan_key: str,
        source_key: str,
        *,
        retry_count: int,
        idempotency_key: str,
        transport: str,
        status: str,
        media_id: int | None = None,
        child_media_ids: tuple[int, ...] = (),
        latest_job_id: str | None = None,
        error_summary: str | None = None,
    ) -> MediaCollectionItemRow:
        """Write the receiver's receipt only for the exact consumed source attempt."""
        if status not in {"processing", "completed", "skipped_existing", "failed", "cancelled", "fallback_ready"}:
            raise ValueError("Unsupported Quick Ingest receipt")
        if error_summary is not None and (status != "failed" or len(error_summary) > 1000):
            raise ValueError("Only a failed receipt can record a bounded error summary.")
        if child_media_ids and (
            transport != "jobs" or not latest_job_id or status != "completed" or media_id is not None
            or any(type(child) is not int or not 0 < child <= 2**63 - 1 for child in child_media_ids)
        ):
            raise ValueError("Child media receipts require a completed Jobs archive without a parent.")
        if status == "completed" and media_id is None and not child_media_ids:
            raise ValueError("A saved receipt requires its original positive media ID.")
        if media_id is not None and (
            status not in {"completed", "skipped_existing"}
            or type(media_id) is not int
            or not 0 < media_id <= 2**63 - 1
        ):
            raise ValueError("This receipt cannot attach the supplied media ID.")
        if latest_job_id is not None and transport != "jobs":
            raise ValueError("Only a Jobs receiver may attach a queued identity.")
        if status == "processing" and (transport != "jobs" or not latest_job_id):
            raise ValueError("A queued receipt requires its original Jobs ID")
        if status == "fallback_ready" and transport != "jobs":
            raise ValueError("Only a rejected Jobs submission may select the direct fallback")
        with self.transaction() as conn:
            binding, row = self._locked_quick_ingest_source(conn, plan_key, source_key)
            if (
                binding["claimed_attempt"] != retry_count
                or binding["attempt_key"] != idempotency_key
                or binding["dispatch_state"] != transport
            ):
                raise QuickIngestPlanConflict("The original source attempt no longer owns this receipt")
            if row.latest_job_id and (
                status == "fallback_ready" or row.latest_job_id != latest_job_id
            ):
                raise QuickIngestPlanConflict("The source has a different accepted job")
            if row.media_id and media_id and row.media_id != media_id:
                raise QuickIngestPlanConflict("The source already has a different saved media ID")
            if (
                row.status in {"completed", "skipped_existing"}
                or row.media_id is not None
                or row.content_item_id is not None
            ):
                return row
            state = (
                "fallback_ready" if status == "fallback_ready" else transport if status == "processing" else "settled"
            )
            self.backend.execute(
                "UPDATE media_collection_items SET status=?, media_id=COALESCE(?, media_id), "
                "latest_job_id=COALESCE(?, latest_job_id), error_summary=COALESCE(?, error_summary), "
                "updated_at=? WHERE user_id=? AND id=?",
                (
                    "processing" if status == "fallback_ready" else status,
                    media_id,
                    latest_job_id,
                    error_summary,
                    _utcnow_iso(),
                    self.user_id,
                    row.id,
                ),
                connection=conn,
            )
            self.backend.execute(
                "UPDATE quick_ingest_plan_sources SET dispatch_state=? WHERE user_id=? AND plan_key=? AND source_key=?",
                (state, self.user_id, plan_key, source_key),
                connection=conn,
            )
            return self._project_plan_state(self.get_media_collection_item(row.id, connection=conn), state)

    def _plan_source_for_item(self, item_id: int) -> dict[str, Any] | None:
        return self.backend.execute(
            "SELECT plan_key, source_key FROM quick_ingest_plan_sources WHERE user_id=? AND item_id=?",
            (self.user_id, item_id),
        ).first

    def is_quick_ingest_plan_attempt_key(self, key: str) -> bool:
        """Identify an owner-scoped key permanently reserved by a plan source."""
        return (
            self.backend.execute(
                "SELECT 1 AS found FROM quick_ingest_plan_attempts WHERE user_id=? AND attempt_key=?",
                (self.user_id, key),
            ).first
            is not None
        )

    def is_quick_ingest_plan_item(self, item_id: int) -> bool:
        """Identify sources that must be submitted through their reserved receiver."""
        return self._plan_source_for_item(item_id) is not None

    def apply_quick_ingest_item_patch(
        self,
        item_id: int,
        fields: dict[str, Any],
    ) -> MediaCollectionItemRow | None:
        """Fence client receipt projections and let ordinary metadata edits use the usual route."""
        protected = {
            "status",
            "retry_count",
            "idempotency_key",
            "media_id",
            "content_item_id",
            "latest_job_id",
            "latest_run_id",
            "source_url",
            "error_summary",
            "warnings",
        }
        if not (protected & fields.keys()) or not (binding := self._plan_source_for_item(item_id)):
            return None
        with self.transaction() as conn:
            _, row = self._locked_quick_ingest_source(conn, **binding)
            if fields.get("retry_count") != row.retry_count or fields.get("idempotency_key") != row.idempotency_key:
                raise QuickIngestPlanConflict("This projection does not identify the current source attempt.")
            if "source_url" in fields:
                raise QuickIngestPlanConflict("Claim the corrected source with its next attempt.")
            changes = {key: value for key, value in fields.items() if getattr(row, key) != value}
            # Only the receiver and its known job can establish a result. The client
            # can stop an unsent reservation before a receiver acquires the same lock.
            cancel_reserved = changes.get("status") == "cancelled" and row.dispatch_state in {"reserved", "unclaimed"}
            allowed = {"status", "error_summary"} if cancel_reserved else set()
            if changes.keys() & (protected - allowed):
                raise QuickIngestPlanConflict("This projection conflicts with the stored processing receipt.")
            if cancel_reserved:
                self.backend.execute(
                    "UPDATE quick_ingest_plan_sources SET dispatch_state='settled' WHERE user_id=? AND item_id=?",
                    (self.user_id, item_id),
                    connection=conn,
                )
            return self.update_media_collection_item(item_id, connection=conn, **changes)

    def _project_known_plan_job(
        self,
        item_id: int,
        status: str,
        job_id: str | None,
        media_id: int | None = None,
        *,
        acknowledged_job: bool = False,
        child_media_ids: tuple[int, ...] = (),
        error_summary: str | None = None,
    ) -> MediaCollectionItemRow | None:
        """Ignore old/unknown workers; Jobs owns retryable failure until its terminal transition."""
        binding = self._plan_source_for_item(item_id)
        if binding is None:
            return None
        row = self.get_quick_ingest_source(**binding)
        if not job_id or row.latest_job_id != job_id or row.dispatch_state != "jobs" or (media_id is None and not acknowledged_job):
            return row
        try:
            return self.finish_quick_ingest_dispatch(
                **binding,
                retry_count=row.retry_count,
                idempotency_key=row.require_plan_attempt_key(),
                transport="jobs",
                status=status,
                media_id=media_id, child_media_ids=child_media_ids, error_summary=error_summary,
                latest_job_id=job_id,
            )
        except QuickIngestPlanConflict:
            return self.get_quick_ingest_source(**binding)

    def create_media_collection(
        self,
        *,
        name: str,
        kind: str,
        description: str | None = None,
        source_url: str | None = None,
        metadata: dict[str, Any] | None = None,
        default_tags: Iterable[str] | None = None,
        connection: Any = None,
    ) -> MediaCollectionRow:
        """Create a stable, user-owned media collection."""
        name_value = str(name or "").strip()
        kind_value = str(kind or "").strip()
        if not name_value:
            raise ValueError("media_collection_name_required")
        if not kind_value:
            raise ValueError("media_collection_kind_required")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("media_collection_metadata_must_be_object")

        now = _utcnow_iso()
        result = self._execute_insert(
            """
            INSERT INTO media_collections (
                user_id, name, kind, description, source_url, metadata_json,
                default_tags_json, deleted, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.user_id,
                name_value,
                kind_value,
                description.strip() if isinstance(description, str) and description.strip() else None,
                source_url.strip() if isinstance(source_url, str) and source_url.strip() else None,
                self._json_dumps_or_none(metadata or {}),
                self._json_dumps_or_none(self._normalize_string_list(default_tags)),
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
                now,
                now,
            ),
            connection=connection,
        )
        collection_id = self._extract_lastrowid(result)
        if not collection_id:
            raise DatabaseError("Failed to insert media collection")
        return self.get_media_collection(collection_id, connection=connection)

    def get_media_collection(self, collection_id: int, *, connection: Any = None, include_items: bool = True) -> MediaCollectionRow:
        """Return collection metadata plus ordered membership."""
        row = self.backend.execute(
            """
            SELECT id, user_id, name, kind, description, source_url, metadata_json,
                   default_tags_json, deleted, created_at, updated_at
            FROM media_collections
            WHERE id = ? AND user_id = ? AND deleted = ?
            """,
            (
                int(collection_id),
                self.user_id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
            ),
            connection=connection,
        ).first
        if not row:
            raise KeyError("media_collection_not_found")
        return self._row_to_media_collection(row, connection=connection, include_items=include_items)

    def list_media_collections(
        self,
        *,
        kind: str | None = None,
        page: int = 1,
        size: int = 20,
    ) -> tuple[list[MediaCollectionRow], int]:
        """List durable media collections for the current user."""
        page_value = max(1, int(page or 1))
        size_value = min(100, max(1, int(size or 20)))
        offset = (page_value - 1) * size_value
        where = ["user_id = ?", "deleted = ?"]
        params: list[Any] = [
            self.user_id,
            self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
        ]
        if kind is not None and str(kind).strip():
            where.append("kind = ?")
            params.append(str(kind).strip())
        where_sql = " AND ".join(where)
        total = _count_row_total(
            self.backend.execute(
                f"SELECT COUNT(*) AS total FROM media_collections WHERE {where_sql}",  # nosec B608
                tuple(params),
            ).first
        )
        rows = self.backend.execute(
            f"""
            SELECT id, user_id, name, kind, description, source_url, metadata_json,
                   default_tags_json, deleted, created_at, updated_at
            FROM media_collections
            WHERE {where_sql}
            ORDER BY updated_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,  # nosec B608
            (*params, size_value, offset),
        ).rows
        return [self._row_to_media_collection(row) for row in rows], total

    def update_media_collection(
        self,
        collection_id: int,
        *,
        name: str | None = None,
        kind: str | None = None,
        description: str | None = None,
        source_url: str | None = None,
        metadata: dict[str, Any] | None = None,
        default_tags: Iterable[str] | None = None,
    ) -> MediaCollectionRow:
        """Update collection-level metadata without changing membership."""
        self.get_media_collection(collection_id)
        fields: list[str] = []
        params: list[Any] = []

        def add_field(field: str, value: Any) -> None:
            fields.append(f"{field} = ?")
            params.append(value)

        if name is not None:
            name_value = str(name).strip()
            if not name_value:
                raise ValueError("media_collection_name_required")
            add_field("name", name_value)
        if kind is not None:
            kind_value = str(kind).strip()
            if not kind_value:
                raise ValueError("media_collection_kind_required")
            add_field("kind", kind_value)
        if description is not None:
            add_field("description", description.strip() if description.strip() else None)
        if source_url is not None:
            add_field("source_url", source_url.strip() if source_url.strip() else None)
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError("media_collection_metadata_must_be_object")
            add_field("metadata_json", self._json_dumps_or_none(metadata))
        if default_tags is not None:
            add_field(
                "default_tags_json",
                self._json_dumps_or_none(self._normalize_string_list(default_tags)),
            )
        if not fields:
            return self.get_media_collection(collection_id)
        add_field("updated_at", _utcnow_iso())
        self.backend.execute(
            f"UPDATE media_collections SET {', '.join(fields)} WHERE id = ? AND user_id = ?",  # nosec B608
            (*params, int(collection_id), self.user_id),
        )
        return self.get_media_collection(collection_id)

    def delete_media_collection(self, collection_id: int) -> bool:
        """Soft-delete a media collection and hide it from collection lists."""
        self.get_media_collection(collection_id)
        self.backend.execute(
            "UPDATE media_collections SET deleted = ?, updated_at = ? WHERE id = ? AND user_id = ?",
            (
                self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
                _utcnow_iso(),
                int(collection_id),
                self.user_id,
            ),
        )
        return True

    def delete_media_collection_item(self, collection_id: int, item_id: int) -> bool:
        """Delete a single item reference from a user-owned media collection."""
        item = self.get_media_collection_item(item_id)
        if item.collection_id != int(collection_id):
            logger.warning(
                "Refused deleting media collection item due to collection mismatch: "
                "item_id={} requested_collection_id={} actual_collection_id={} user_id={}",
                int(item_id),
                int(collection_id),
                item.collection_id,
                self.user_id,
            )
            raise KeyError(
                f"media_collection_item_not_found (collection_id={int(collection_id)}, item_id={int(item_id)})"
            )
        self.backend.execute(
            "DELETE FROM media_collection_items WHERE id = ? AND collection_id = ? AND user_id = ?",
            (int(item_id), int(collection_id), self.user_id),
        )
        return True

    def _lock_media_collection_ordinals(self, collection_id: int, connection: Any) -> None:
        """Serialize position choices before reading the maximum, including for an empty collection."""
        postgres = self.backend.backend_type == BackendType.POSTGRESQL
        # SQLite already holds the writer reservation from BEGIN IMMEDIATE.
        query = "SELECT id FROM media_collections WHERE id = ? AND user_id = ? AND deleted = ?"
        if postgres:
            query += " FOR UPDATE"
        row = self.backend.execute(
            query,
            (int(collection_id), self.user_id, self._coerce_bool_flag(False, postgres=postgres)),
            connection=connection,
        ).first
        if not row:
            raise KeyError("media_collection_not_found")

    def _next_media_collection_ordinal(self, collection_id: int, connection: Any = None) -> int:
        row = self.backend.execute(
            """
            SELECT COALESCE(MAX(ordinal), 0) + 1 AS next_ordinal
            FROM media_collection_items
            WHERE collection_id = ? AND user_id = ?
            """,
            (int(collection_id), self.user_id),
            connection=connection,
        ).first
        if not row:
            return 1
        return int(row.get("next_ordinal") or 1)

    def _check_media_collection_move(
        self,
        item: MediaCollectionItemRow,
        ordinal: int,
        connection: Any,
    ) -> None:
        """Coordinate explicit moves with appends under the same collection lock."""
        if self.backend.backend_type == BackendType.POSTGRESQL:
            # Quick Ingest patches also take the item lock before touching the parent.
            self.backend.execute(
                "SELECT id FROM media_collection_items WHERE user_id=? AND id=? FOR UPDATE",
                (self.user_id, item.id),
                connection=connection,
            )
        self._lock_media_collection_ordinals(item.collection_id, connection)
        row = self.backend.execute(
            """
            SELECT id
            FROM media_collection_items
            WHERE collection_id = ? AND user_id = ? AND ordinal = ? AND id != ?
            """,
            (item.collection_id, self.user_id, ordinal, item.id),
            connection=connection,
        ).first
        if row:
            raise ValueError("media_collection_item_ordinal_duplicate")

    def add_media_collection_item(
        self,
        *,
        collection_id: int,
        source_url: str,
        normalized_source_id: str | None = None,
        source_kind: str | None = None,
        status: str = "planned",
        ordinal: int | None = None,
        title: str | None = None,
        speaker: str | None = None,
        published_at: str | None = None,
        track: str | None = None,
        duplicate_status: str = "unknown",
        media_id: int | None = None,
        content_item_id: int | None = None,
        latest_job_id: str | None = None,
        latest_run_id: int | None = None,
        idempotency_key: str | None = None,
        retry_count: int = 0,
        error_summary: str | None = None,
        warnings: Iterable[str] | None = None,
        metadata: dict[str, Any] | None = None,
        tags: Iterable[str] | None = None,
        connection: Any = None,
    ) -> MediaCollectionItemRow:
        """Add an unresolved planned/source item to a media collection."""
        with (self.transaction() if connection is None else contextlib.nullcontext(connection)) as conn:
            self._lock_media_collection_ordinals(collection_id, conn)
            source_url_value = str(source_url or "").strip()
            if not source_url_value:
                raise ValueError("media_collection_item_source_url_required")
            if metadata is not None and not isinstance(metadata, dict):
                raise ValueError("media_collection_item_metadata_must_be_object")
            status_value = self._normalize_collection_status(status)
            ordinal_value = int(ordinal) if ordinal is not None else self._next_media_collection_ordinal(collection_id, conn)
            if ordinal_value < 1:
                raise ValueError("media_collection_item_ordinal_invalid")

            now = _utcnow_iso()
            inserted = self.backend.execute(
                """
                INSERT INTO media_collection_items (
                    user_id, collection_id, ordinal, source_url, normalized_source_id,
                    source_kind, title, speaker, published_at, track, duplicate_status,
                    status, media_id, content_item_id, latest_job_id, latest_run_id,
                    idempotency_key, retry_count, error_summary, warnings_json,
                    metadata_json, tags_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (user_id, collection_id, ordinal) DO NOTHING RETURNING id
                """,
                (
                    self.user_id,
                    int(collection_id),
                    ordinal_value,
                    source_url_value,
                    normalized_source_id.strip() if isinstance(normalized_source_id, str) and normalized_source_id.strip() else None,
                    source_kind.strip() if isinstance(source_kind, str) and source_kind.strip() else None,
                    title.strip() if isinstance(title, str) and title.strip() else None,
                    speaker.strip() if isinstance(speaker, str) and speaker.strip() else None,
                    published_at.strip() if isinstance(published_at, str) and published_at.strip() else None,
                    track.strip() if isinstance(track, str) and track.strip() else None,
                    str(duplicate_status or "unknown").strip() or "unknown",
                    status_value,
                    int(media_id) if media_id is not None else None,
                    int(content_item_id) if content_item_id is not None else None,
                    latest_job_id.strip() if isinstance(latest_job_id, str) and latest_job_id.strip() else None,
                    int(latest_run_id) if latest_run_id is not None else None,
                    idempotency_key.strip() if isinstance(idempotency_key, str) and idempotency_key.strip() else None,
                    max(0, int(retry_count or 0)),
                    error_summary.strip() if isinstance(error_summary, str) and error_summary.strip() else None,
                    self._json_dumps_or_none(self._normalize_string_list(warnings)),
                    self._json_dumps_or_none(metadata or {}),
                    self._json_dumps_or_none(self._normalize_string_list(tags)),
                    now,
                    now,
                ),
                connection=conn,
            ).first
            if not inserted:
                raise ValueError("media_collection_item_ordinal_duplicate")
            self.backend.execute(
                "UPDATE media_collections SET updated_at = ? WHERE id = ? AND user_id = ?",
                (now, int(collection_id), self.user_id),
                connection=conn,
            )
            return self.get_media_collection_item(int(inserted["id"]), connection=conn)

    def get_media_collection_item(self, item_id: int, *, connection: Any = None) -> MediaCollectionItemRow:
        row = self.backend.execute(
            """
            SELECT id, user_id, collection_id, ordinal, source_url, normalized_source_id,
                   source_kind, title, speaker, published_at, track, duplicate_status,
                   status, media_id, content_item_id, latest_job_id, latest_run_id,
                   idempotency_key, retry_count, error_summary, warnings_json,
                   metadata_json, tags_json, created_at, updated_at
            FROM media_collection_items
            WHERE id = ? AND user_id = ?
            """,
            (int(item_id), self.user_id),
            connection=connection,
        ).first
        if not row:
            raise KeyError("media_collection_item_not_found")
        return self._row_to_media_collection_item(row)

    def repair_media_collection_item_source(
        self, item: MediaCollectionItemRow, source_url: str, retry_count: int, idempotency_key: str,
    ) -> MediaCollectionItemRow | None:
        """Bind an unresolved collection slot to the corrected URL before retrying it."""
        metadata = {k: v for k, v in item.metadata.items()
                    if k not in {"playlist_id", "playlist_title", "duplicate_policy"}}
        now = _utcnow_iso()
        with self.transaction() as conn:
            result = self.backend.execute(
                """
                UPDATE media_collection_items
                SET source_url = ?, normalized_source_id = NULL, source_kind = NULL,
                    duplicate_status = 'unknown', metadata_json = ?, retry_count = ?,
                    idempotency_key = ?, updated_at = ?
                WHERE id = ? AND user_id = ? AND updated_at = ?
                  AND status IN ('planned', 'submit_failed', 'failed', 'cancelled')
                  AND media_id IS NULL AND content_item_id IS NULL
                  AND (retry_count < ? OR (retry_count = ? AND idempotency_key = ? AND source_url = ?))
                """,
                (source_url, self._json_dumps_or_none(metadata), retry_count, idempotency_key, now,
                 item.id, self.user_id, item.updated_at, retry_count, retry_count, idempotency_key, source_url),
                connection=conn,
            )
            if not result.rowcount:
                return None
            self.backend.execute(
                "UPDATE media_collections SET updated_at = ? WHERE id = ? AND user_id = ?",
                (now, item.collection_id, self.user_id), connection=conn,
            )
        return self.get_media_collection_item(item.id)

    def update_media_collection_item(
        self,
        item_id: int,
        *,
        ordinal: int | None = None,
        title: str | None = None,
        speaker: str | None = None,
        published_at: str | None = None,
        track: str | None = None,
        duplicate_status: str | None = None,
        status: str | None = None,
        media_id: int | None = None,
        content_item_id: int | None = None,
        latest_job_id: str | None = None,
        latest_run_id: int | None = None,
        idempotency_key: str | None = None,
        retry_count: int | None = None,
        error_summary: str | None = None,
        warnings: Iterable[str] | None = None,
        metadata: dict[str, Any] | None = None,
        tags: Iterable[str] | None = None,
        connection: Any = None,
    ) -> MediaCollectionItemRow:
        """Update a planned/resolved collection item without touching content_items."""
        existing = self.get_media_collection_item(item_id, connection=connection)
        fields: list[str] = []
        params: list[Any] = []

        def add_field(field: str, value: Any) -> None:
            fields.append(f"{field} = ?")
            params.append(value)

        ordinal_value = int(ordinal) if ordinal is not None else None
        if ordinal_value is not None:
            if ordinal_value < 1:
                raise ValueError("media_collection_item_ordinal_invalid")
            add_field("ordinal", ordinal_value)
        if title is not None:
            add_field("title", title.strip() if title.strip() else None)
        if speaker is not None:
            add_field("speaker", speaker.strip() if speaker.strip() else None)
        if published_at is not None:
            add_field("published_at", published_at.strip() if published_at.strip() else None)
        if track is not None:
            add_field("track", track.strip() if track.strip() else None)
        if duplicate_status is not None:
            add_field("duplicate_status", str(duplicate_status or "unknown").strip() or "unknown")
        if status is not None:
            add_field("status", self._normalize_collection_status(status))
        if media_id is not None:
            add_field("media_id", int(media_id))
        if content_item_id is not None:
            add_field("content_item_id", int(content_item_id))
        if latest_job_id is not None:
            add_field("latest_job_id", latest_job_id.strip() if latest_job_id.strip() else None)
        if latest_run_id is not None:
            add_field("latest_run_id", int(latest_run_id))
        if idempotency_key is not None:
            add_field("idempotency_key", idempotency_key.strip() if idempotency_key.strip() else None)
        if retry_count is not None:
            add_field("retry_count", max(0, int(retry_count)))
        if error_summary is not None:
            add_field("error_summary", error_summary.strip() if error_summary.strip() else None)
        if warnings is not None:
            add_field("warnings_json", self._json_dumps_or_none(self._normalize_string_list(warnings)))
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise ValueError("media_collection_item_metadata_must_be_object")
            add_field("metadata_json", self._json_dumps_or_none(metadata))
        if tags is not None:
            add_field("tags_json", self._json_dumps_or_none(self._normalize_string_list(tags)))
        if not fields:
            return existing
        transaction = (
            self.transaction()
            if ordinal_value is not None and connection is None
            else contextlib.nullcontext(connection)
        )
        with transaction as conn:
            if ordinal_value is not None:
                self._check_media_collection_move(existing, ordinal_value, conn)
            now = _utcnow_iso()
            add_field("updated_at", now)
            self.backend.execute(
                f"UPDATE media_collection_items SET {', '.join(fields)} WHERE id = ? AND user_id = ?",  # nosec B608
                (*params, int(item_id), self.user_id), connection=conn,
            )
            self.backend.execute(
                "UPDATE media_collections SET updated_at = ? WHERE id = ? AND user_id = ?",
                (now, existing.collection_id, self.user_id), connection=conn,
            )
            return self.get_media_collection_item(item_id, connection=conn)

    def update_media_collection_item_status(
        self,
        item_id: int,
        *,
        status: str,
        error_summary: str | None = None,
        warnings: Iterable[str] | None = None,
        latest_job_id: str | None = None,
        latest_run_id: int | None = None,
        acknowledged_job: bool = False,
        child_media_ids: tuple[int, ...] = (),
    ) -> MediaCollectionItemRow:
        """Update processing status without losing source metadata."""
        if projected := self._project_known_plan_job(
            item_id, status, latest_job_id, acknowledged_job=acknowledged_job,
            child_media_ids=child_media_ids, error_summary=error_summary if status == "failed" else None,
        ):
            return projected
        return self.update_media_collection_item(
            item_id,
            status=status,
            error_summary=error_summary,
            warnings=warnings,
            latest_job_id=latest_job_id,
            latest_run_id=latest_run_id,
        )

    def resolve_media_collection_item(
        self,
        item_id: int,
        *,
        media_id: int,
        content_item_id: int | None = None,
        status: str = "completed",
        latest_job_id: str | None = None,
        latest_run_id: int | None = None,
    ) -> MediaCollectionItemRow:
        """Resolve a planned item to an existing or newly created media row."""
        if projected := self._project_known_plan_job(item_id, status, latest_job_id, media_id):
            return projected
        return self.update_media_collection_item(
            item_id,
            status=status,
            media_id=media_id,
            content_item_id=content_item_id,
            latest_job_id=latest_job_id,
            latest_run_id=latest_run_id,
            error_summary="",
            warnings=[],
        )

    def apply_reading_import_once(
        self, job_uuid: str, apply: Callable[[Any], dict[str, Any]],
    ) -> dict[str, Any]:
        """Commit item changes and their reply together, or replay the original reply."""
        key = (self.user_id, job_uuid)
        with self.transaction() as conn:
            reservation = self.backend.execute(
                "INSERT INTO reading_import_receipts (user_id, job_uuid) VALUES (?, ?) "
                "ON CONFLICT (user_id, job_uuid) DO NOTHING",
                key, connection=conn,
            )
            if reservation.rowcount == 0:
                row = self.backend.execute(
                    "SELECT result_json FROM reading_import_receipts WHERE user_id=? AND job_uuid=?",
                    key, connection=conn,
                ).first
                if row is None:
                    raise RuntimeError("Reading import receipt unavailable")
                receipt_result: dict[str, Any] = json.loads(row["result_json"])
                return receipt_result
            result = apply(conn)
            self.backend.execute(
                "UPDATE reading_import_receipts SET result_json=? WHERE user_id=? AND job_uuid=?",
                (json.dumps(result), *key), connection=conn,
            )
            return result

    def upsert_feed_item(
        self,
        *,
        connection: Any,
        source_id: int,
        source_uid: str,
        origin: str,
        url: str,
        canonical: str,
        candidate: dict[str, Any],
        tags: list[str],
        job_id: int | None,
        run_id: int | None,
        preserve_content: bool = False,
        expected_article_uid: str | None = None,
    ) -> ContentItemRow | None:
        """Insert by canonical URL, or refresh verified feed fields only.

        Do not participate in hash deduplication. Conflict losers lock and check
        the current row, including its original URL, before changing anything.
        A poll reusing an enriched item updates provenance without replacing its text.
        """
        from tldw_Server_API.app.core.Watchlists.delivery import article_key

        reading_bookmark_store.writer_barrier(self, connection)
        execute = partial(self.backend.execute, connection=connection)
        now = _utcnow_iso()
        summary = (candidate.get("summary") or "")[:600]
        title = candidate.get("title") or "Untitled"
        media_id = candidate.get("media_id")
        metadata = json.dumps(
            {
                "origin": origin,
                "source_id": source_id,
                "source_uid": source_uid,
                "tags": tags,
                "feed_owned": True,
                "media_uuid": candidate.get("media_uuid"),
            }
        )
        lookup = """SELECT * FROM content_items WHERE user_id = ?
                    AND (canonical_url IN (?, ?) OR url IN (?, ?)) LIMIT 2"""
        if self.backend.backend_type == BackendType.POSTGRESQL:
            lookup += " FOR UPDATE"
        params = (self.user_id, canonical, url, canonical, url)
        existing = execute(lookup, params).rows
        if expected_article_uid and (len(existing) != 1 or existing[0]["uid"] != expected_article_uid):
            # A deleted or replaced personal article cannot be recreated or rebound on retry.
            return None
        if not existing:
            uid = str(uuid4())
            row = execute(
                """INSERT INTO content_items (uid,user_id,origin,origin_type,origin_id,url,canonical_url,
                       title,summary,word_count,published_at,status,metadata_json,media_id,job_id,run_id,
                       source_id,created_at,updated_at)
                   VALUES(?,?,?,'rss',?,?,?,?,?,?,?,'new',?,?,?,?,?,?,?)
                   ON CONFLICT DO NOTHING RETURNING *""",
                (
                    uid,
                    self.user_id,
                    origin,
                    source_id,
                    url,
                    canonical,
                    title,
                    summary,
                    len(summary.split()),
                    candidate.get("published"),
                    metadata,
                    media_id,
                    job_id,
                    run_id,
                    source_id,
                    now,
                    now,
                ),
            ).first
            if row:
                item = self._finish_content_item_edit(connection, row["id"], None, tags, "add_tags")
                item.is_new = item.content_changed = True
                return item
            existing = execute(lookup, params).rows
        if len(existing) != 1:
            return None
        previous = existing[0]
        if article_key(previous["url"]) != canonical or article_key(previous["canonical_url"]) != canonical:
            return None
        try:
            prior_meta = json.loads(previous["metadata_json"] or "{}")
        except (TypeError, ValueError):
            prior_meta = {}
        if (
            previous["origin_type"] != "rss"
            or previous["content_hash"] is not None
            or not isinstance(prior_meta, dict)
            or not prior_meta.get("feed_owned")
        ):
            # User saves are eligible counterparts, never feed edit targets.
            return self._row_to_content_item(previous)
        same_source = prior_meta.get("source_uid") == source_uid
        row = execute(
            """UPDATE content_items SET title=COALESCE(NULLIF(?,''),title),
                  summary=COALESCE(NULLIF(?,''),summary),published_at=COALESCE(?,published_at),
                  media_id=COALESCE(media_id,?),job_id=COALESCE(?,job_id),run_id=COALESCE(?,run_id),
                  updated_at=?
               WHERE user_id=? AND uid=? AND url=? AND canonical_url=? RETURNING *""",
            (
                None if preserve_content else candidate.get("title"),
                None if preserve_content else summary,
                candidate.get("published"),
                media_id,
                job_id if same_source else None,
                run_id if same_source else None,
                now,
                self.user_id,
                previous["uid"],
                previous["url"],
                previous["canonical_url"],
            ),
        ).first
        if not row:
            return None
        tags = [
            t["name"]
            for t in execute(
                """SELECT t.name FROM collection_tags t JOIN content_item_tags c ON c.tag_id=t.id
               WHERE t.user_id=? AND c.item_id=? ORDER BY t.name""",
                (self.user_id, row["id"]),
            ).rows
        ]
        changed = previous.get("summary") != row["summary"] or previous.get("title") != row["title"]
        if changed:
            self._update_content_fts_entry(
                row["id"],
                title=row["title"],
                summary=row["summary"],
                notes=row["notes"],
                tags=sorted(tags),
                metadata_json=row["metadata_json"],
                previous_title=previous.get("title"),
                previous_summary=previous.get("summary"),
                previous_notes=previous.get("notes"),
                previous_metadata_json=previous.get("metadata_json"),
                previous_tags=sorted(tags),
                has_previous_entry=True,
                connection=connection,
            )
        return self._row_to_content_item(row, tags, content_changed=changed)

    def expire_feed_item(self, uid: str, canonical: str, *, connection: Any) -> None:
        """Drop an unreferenced feed-owned projection only if no independent save exists."""
        from tldw_Server_API.app.core.Watchlists.delivery import article_key

        execute = partial(self.backend.execute, connection=connection)
        sql = """SELECT * FROM content_items WHERE user_id=? AND uid=? AND canonical_url=?
                 AND origin_type='rss' AND favorite=0 AND status IN ('new','read','unread')
                 AND notes IS NULL AND content_hash IS NULL
                 AND NOT EXISTS (SELECT 1 FROM media_collection_items m
                                 WHERE m.user_id=content_items.user_id AND m.content_item_id=content_items.id)
                 AND NOT EXISTS (SELECT 1 FROM reading_highlights h
                                 WHERE h.user_id=content_items.user_id AND h.item_id=content_items.id)
                 AND NOT EXISTS (SELECT 1 FROM content_item_note_links l
                                 WHERE l.user_id=content_items.user_id AND l.item_id=content_items.id)"""
        if self.backend.backend_type == BackendType.POSTGRESQL:
            sql += " FOR UPDATE"
        row = execute(sql, (self.user_id, uid, canonical)).first
        if not row or article_key(row["url"]) != canonical:
            return
        tags = [
            t["name"]
            for t in execute(
                """SELECT t.name FROM collection_tags t JOIN content_item_tags c ON c.tag_id=t.id
               WHERE t.user_id=? AND c.item_id=? ORDER BY t.name""",
                (self.user_id, row["id"]),
            ).rows
        ]
        try:
            meta = json.loads(row["metadata_json"] or "{}")
        except (TypeError, ValueError):
            return
        if not isinstance(meta, dict) or not meta.get("feed_owned") or sorted(meta.get("tags", [])) != tags:
            return
        execute("DELETE FROM content_item_tags WHERE item_id=?", (row["id"],))
        execute("DELETE FROM content_items WHERE user_id=? AND uid=?", (self.user_id, uid))
        self._delete_content_fts_entry(
            row["id"],
            title=row["title"],
            summary=row["summary"],
            notes=row["notes"],
            tags=tags,
            metadata_json=row["metadata_json"],
            connection=connection,
        )

    def upsert_content_item(
        self,
        *,
        origin: str,
        origin_type: str | None = None,
        origin_id: int | None = None,
        url: str | None,
        canonical_url: str | None,
        domain: str | None,
        title: str | None,
        summary: str | None,
        notes: str | None = None,
        content_hash: str | None,
        word_count: int | None,
        published_at: str | None,
        status: str | None = None,
        favorite: bool | None = None,
        metadata: dict[str, Any] | None = None,
        media_id: int | None = None,
        job_id: int | None = None,
        run_id: int | None = None,
        source_id: int | None = None,
        read_at: str | None = None,
        tags: Iterable[str] | None = None,
        merge_tags: bool = False,
        preserve_existing_on_null: bool = False,
        selected_article_uid: str | None = None,
        connection: Any = None,
    ) -> ContentItemRow:
        """Upsert the item and its scoped tag/search state in one writer transaction."""
        now = _utcnow_iso()
        alias = (status or "").strip().lower()
        if alias in {"read", "unread"}:
            # Imports may seed a new article, but redelivery cannot override a decision.
            read_at = (read_at or now) if alias == "read" else None
            status = "saved"
        fields = {
            "origin_type": origin_type,
            "origin_id": origin_id,
            "url": url,
            "canonical_url": canonical_url,
            "domain": domain,
            "title": title,
            "summary": summary,
            "notes": notes,
            "content_hash": content_hash,
            "word_count": word_count,
            "published_at": published_at,
            "status": status,
            "media_id": media_id,
            "job_id": job_id,
            "run_id": run_id,
            "source_id": source_id,
            "read_at": read_at,
        }
        selectors = (("canonical_url", canonical_url or url), ("content_hash", content_hash), ("url", url))

        def lookup(conn: Any) -> dict[str, Any] | None:
            for column, value in selectors:
                if value:
                    # Selector columns come from the fixed tuple above. The row lock serializes
                    # changes before reading its old fields and the exact text indexed by FTS.
                    query = f"SELECT * FROM content_items WHERE user_id = ? AND {column} = ?"  # nosec B608
                    if self.backend.backend_type == BackendType.POSTGRESQL:
                        query += " FOR UPDATE"
                    existing = self.backend.execute(query, (self.user_id, value), connection=conn).first
                    if existing:
                        return existing
            return None

        def values(existing: dict[str, Any] | None) -> dict[str, Any]:
            prior = existing if existing and preserve_existing_on_null else {}
            data = {key: value if value is not None else prior.get(key) for key, value in fields.items()}
            data["canonical_url"] = data["canonical_url"] or data["url"]
            data["domain"] = data["domain"] or self._domain_from_url(data["canonical_url"])
            data["status"] = data["status"] or "new"
            data["favorite"] = int(prior.get("favorite") or 0) if favorite is None else int(bool(favorite))
            data["metadata_json"] = prior.get("metadata_json")
            if metadata:
                merged = {}
                if data["metadata_json"]:
                    try:
                        merged = json.loads(data["metadata_json"])
                    except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
                        pass
                merged.update(metadata)
                try:
                    data["metadata_json"] = json.dumps(merged, ensure_ascii=False)
                except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                    logger.debug(f"Failed to encode collections metadata: {exc}")
                    data["metadata_json"] = None
            data["origin"] = origin
            data["updated_at"] = now
            return data

        with (contextlib.nullcontext(connection) if connection is not None else self.transaction()) as conn:
            reading_bookmark_store.writer_barrier(self, conn)
            existing = lookup(conn)
            # An empty selection is an explicit create-only intent, distinct from an unguarded upsert.
            if selected_article_uid is not None and (existing["uid"] if existing else "") != selected_article_uid:
                raise ReaderConflict("stale_collection_article")
            if existing is None:
                data = values(None)
                # A competing insert of the same canonical URL or hash can win while
                # we wait. DO NOTHING leaves the PostgreSQL transaction usable for the lookup.
                placeholders = ", ".join("?" for _ in data)
                result = self.backend.execute(
                    f"INSERT INTO content_items (user_id, created_at, {', '.join(data)}) "  # nosec B608 -- fixed field names.
                    f"VALUES (?, ?, {placeholders}) ON CONFLICT DO NOTHING RETURNING id",
                    (self.user_id, now, *data.values()),
                    connection=conn,
                ).first
                if result:
                    row = self._finish_content_item_edit(conn, int(result["id"]), None, tags, "add_tags")
                    row.is_new = row.content_changed = True
                    return row
                if selected_article_uid == "":
                    # A competing insert won after lookup. Never transfer the reader's intent to it.
                    raise ReaderConflict("stale_collection_article")
                existing = lookup(conn)
                if existing is None:
                    raise DatabaseError("Conflicting content item could not be resolved")

            item_id = int(existing["id"])
            old_tags = self._fetch_tags_for_item_ids([item_id], connection=conn)
            previous = self._row_to_content_item(existing, old_tags.get(item_id, []))
            if origin_type in {"site", "forum"} and preserve_existing_on_null and (
                existing["origin"] != origin or existing["origin_type"] != origin_type
                or existing["source_id"] != source_id or existing["url"] != url
            ):
                # A matching URL or hash does not transfer ownership of a personal article.
                return previous
            data = values(existing)
            # Only explicit reader actions may replace the current read decision.
            data.pop("read_at", None)
            if (origin == "reading" or alias in {"read", "unread"}) and existing["status"] in {"saved", "archived", "reading"}:
                data["status"] = existing["status"]
            assignments = ", ".join(f"{column} = ?" for column in data)
            self.backend.execute(
                f"UPDATE content_items SET {assignments} WHERE id = ? AND user_id = ?",  # nosec B608 -- fixed field names.
                (*data.values(), item_id, self.user_id),
                connection=conn,
            )
            row = self._finish_content_item_edit(
                conn, item_id, previous, tags, "add_tags" if merge_tags else "replace_tags"
            )
            row.content_changed = previous.content_hash != row.content_hash
            return row

    def list_content_items(
        self,
        *,
        ids: Iterable[int] | None = None,
        q: str | None = None,
        tags: Iterable[str] | None = None,
        domain: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        status: Iterable[str] | None = None,
        favorite: bool | None = None,
        job_id: int | None = None,
        run_id: int | None = None,
        origin: str | None = None,
        page: int = 1,
        size: int = 20,
        offset: int | None = None,
        limit: int | None = None,
        sort: str | None = None,
    ) -> tuple[list[ContentItemRow], int]:
        where: list[str] = ["ci.user_id = ?"]
        params: list[Any] = [self.user_id]
        joins: list[str] = []

        if ids:
            id_list = [int(i) for i in ids]
            if id_list:
                placeholders = ",".join("?" for _ in id_list)
                where.append(f"ci.id IN ({placeholders})")
                params.extend(id_list)

        if domain:
            where.append("ci.domain = ?")
            params.append(domain)

        if date_from:
            where.append("ci.created_at >= ?")
            params.append(date_from)

        if date_to:
            where.append("ci.created_at <= ?")
            params.append(date_to)

        if job_id is not None:
            where.append("ci.job_id = ?")
            params.append(int(job_id))

        if run_id is not None:
            where.append("ci.run_id = ?")
            params.append(int(run_id))

        if origin:
            where.append("ci.origin = ?")
            params.append(origin)

        status_filters: list[str] = []
        if status:
            status_filters = [status.lower()] if isinstance(status, str) else [str(s).lower() for s in status if s]
        if status_filters:
            # Read state constrains the allowed placements before LIMIT and total count.
            reads = {"read", "unread"}.intersection(status_filters)
            if reads == {"read"}:
                where.append("ci.read_at IS NOT NULL")
            elif reads == {"unread"}:
                where.append("ci.read_at IS NULL")
            placements = [status for status in status_filters if status not in {"read", "unread"}]
            if placements:
                placeholders = ",".join("?" for _ in placements)
                where.append(f"LOWER(ci.status) IN ({placeholders})")
                params.extend(placements)

        if favorite is not None:
            where.append("ci.favorite = ?")
            params.append(1 if favorite else 0)

        tag_filters = dedupe_keywords(tags or [])
        if tag_filters:
            tag_ids = match_tag_ids(self.backend, COLLECTION_TAGS, self.user_id, tag_filters, all_matches=True)
            if len(tag_ids) < len(tag_filters):
                return [], 0
            for ids in tag_ids.values():
                marks = ", ".join("?" for _ in ids)
                where.append(f"EXISTS (SELECT 1 FROM content_item_tags cit WHERE cit.item_id = ci.id AND cit.tag_id IN ({marks}))")  # nosec B608
                params.extend(ids)

        def _apply_like_search(where_clause: list[str], clause_params: list[Any]) -> None:
            q_like = f"%{q.lower()}%"
            # Tags match by identity substring (SQLite LOWER() cannot fold "É" or "ß"), so "%" and
            # "_" in q are literal for tags while title/summary/notes still treat them as LIKE wildcards.
            tag_ids = [int(row["id"]) for row in tags_containing(self.backend, COLLECTION_TAGS, self.user_id, q or "")]
            tag_match = f"cit_q.tag_id IN ({', '.join('?' for _ in tag_ids)})" if tag_ids else "1 = 0"  # nosec B608
            where_clause.append(
                "("
                "LOWER(COALESCE(ci.title, '')) LIKE ? OR "
                "LOWER(COALESCE(ci.summary, '')) LIKE ? OR "
                "LOWER(COALESCE(ci.notes, '')) LIKE ? OR "
                f"EXISTS (SELECT 1 FROM content_item_tags cit_q WHERE cit_q.item_id = ci.id AND {tag_match})"  # nosec B608
                ")"
            )
            clause_params.extend([q_like, q_like, q_like, *tag_ids])

        def _execute_query(
            where_clause: list[str],
            clause_params: list[Any],
            query_joins: list[str],
            fts_joined: bool,
        ) -> tuple[list[ContentItemRow], int]:
            where_sql = " AND ".join(where_clause) if where_clause else "1=1"
            joins_sql = f" {' '.join(query_joins)}" if query_joins else ""
            base_from = f"FROM content_items ci{joins_sql}"
            subquery = f"SELECT ci.id {base_from} WHERE {where_sql}"
            count_sql = f"SELECT COUNT(*) AS cnt FROM ({subquery}) AS subq"  # nosec B608

            resolved_limit = limit if isinstance(limit, int) and limit > 0 else size
            resolved_offset = offset if isinstance(offset, int) and offset >= 0 else max(0, (page - 1) * size)

            sort_key = (sort or "").strip().lower()
            order_by = "ci.updated_at DESC, ci.id DESC"
            if sort_key == "updated_asc":
                order_by = "ci.updated_at ASC, ci.id ASC"
            elif sort_key == "created_desc":
                order_by = "ci.created_at DESC, ci.id DESC"
            elif sort_key == "created_asc":
                order_by = "ci.created_at ASC, ci.id ASC"
            elif sort_key == "title_asc":
                order_by = "ci.title ASC, ci.id ASC"
            elif sort_key == "title_desc":
                order_by = "ci.title DESC, ci.id DESC"
            elif sort_key == "relevance" and fts_joined and not tag_filters or not sort_key and fts_joined and not tag_filters:
                order_by = "bm25(content_items_fts) ASC, ci.updated_at DESC, ci.id DESC"
            rows_sql = f"""
                SELECT
                    ci.id, ci.uid, ci.user_id, ci.origin, ci.origin_type, ci.origin_id, ci.url, ci.canonical_url,
                    ci.domain, ci.title, ci.summary, ci.notes, ci.content_hash, ci.word_count, ci.published_at,
                    ci.status, ci.favorite, ci.metadata_json, ci.media_id, ci.job_id, ci.run_id,
                    ci.source_id, ci.read_at, ci.read_version, ci.created_at, ci.updated_at
                {base_from}
                WHERE {where_sql}
                ORDER BY {order_by}
                LIMIT ? OFFSET ?
            """
            row_params = tuple(clause_params + [resolved_limit, resolved_offset])
            with self._read_snapshot() as connection:
                total = int(
                    self.backend.execute(
                        count_sql,
                        tuple(clause_params),
                        connection=connection,
                    ).scalar
                    or 0
                )
                rows = self.backend.execute(
                    rows_sql,
                    row_params,
                    connection=connection,
                ).rows
                item_ids = [int(r.get("id")) for r in rows]
                tags_map = self._fetch_tags_for_item_ids(
                    item_ids,
                    connection=connection,
                )
            content_rows = [self._row_to_content_item(r, tags_map.get(int(r.get("id")), [])) for r in rows]
            return content_rows, total

        if q:
            q = q.strip()
        if q and self._fts_available:
            for fts_query in self._fts_query_candidates(q):
                if not fts_query:
                    continue
                fts_where = list(where)
                fts_params = list(params)
                fts_joins = list(joins)
                fts_joins.append("INNER JOIN content_items_fts ON content_items_fts.rowid = ci.id")
                fts_where.append("content_items_fts MATCH ?")
                fts_params.append(fts_query)
                try:
                    return _execute_query(fts_where, fts_params, fts_joins, True)
                except DatabaseError as exc:
                    if not self._is_fts_query_error(exc):
                        raise

        if q:
            like_where = list(where)
            like_params = list(params)
            like_joins = list(joins)
            _apply_like_search(like_where, like_params)
            return _execute_query(like_where, like_params, like_joins, False)

        return _execute_query(where, params, joins, False)

    def update_content_item(
        self,
        item_id: int,
        *,
        status: str | None = None,
        favorite: bool | None = None,
        tags: Iterable[str] | None = None,
        tag_action: Literal["add_tags", "remove_tags", "replace_tags"] = "replace_tags",
        metadata: dict[str, Any] | None = None,
        title: str | None = None,
        summary: str | None = None,
        notes: str | None = None,
        read_at: str | None = None,
        clear_read_at: bool = False,
        expected_item: ContentItemRow | None = None,
        connection: Any = None,
    ) -> ContentItemRow:
        """Update persisted content item fields and tags."""
        with (self.transaction() if connection is None else contextlib.nullcontext(connection)) as conn:
            reading_bookmark_store.writer_barrier(self, conn)
            existing = self._read_content_item(item_id, conn, for_update=True)
            if expected_item is not None and (
                (existing.id, existing.user_id, existing.origin, existing.created_at, existing.canonical_url)
                != (expected_item.id, expected_item.user_id, expected_item.origin, expected_item.created_at,
                    expected_item.canonical_url)
            ):
                raise KeyError("content_item_changed")
            updates: list[str] = []
            params: list[Any] = []
            if status is not None:
                updates.append("status = ?")
                params.append(status)
            if favorite is not None:
                updates.append("favorite = ?")
                params.append(1 if favorite else 0)
            if title is not None:
                updates.append("title = ?")
                params.append(title)
            if summary is not None:
                updates.append("summary = ?")
                params.append(summary)
            if notes is not None:
                updates.append("notes = ?")
                params.append(notes)
            if read_at is not None or clear_read_at:
                updates.extend(("read_at = ?", "read_version = read_version + 1"))
                params.append(read_at)

            metadata_json = None
            if metadata is not None:
                current_meta: dict[str, Any] = {}
                if existing.metadata_json:
                    try:
                        current_meta = json.loads(existing.metadata_json)
                    except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
                        current_meta = {}
                current_meta.update(metadata)
                metadata_json = json.dumps(current_meta, ensure_ascii=False)
                updates.append("metadata_json = ?")
                params.append(metadata_json)

            if updates:
                updates.append("updated_at = ?")
                params.append(_utcnow_iso())
                params.extend([item_id, self.user_id])
                self.backend.execute(
                    f"UPDATE content_items SET {', '.join(updates)} WHERE id = ? AND user_id = ?",  # nosec B608
                    tuple(params),
                    connection=conn,
                )

            return self._finish_content_item_edit(conn, item_id, existing, tags, tag_action)

    def delete_content_item(self, item_id: int) -> None:
        """Hard-delete the owned item, its links and its highlights together."""
        with self.transaction() as connection:
            reading_bookmark_store.writer_barrier(self, connection)
            query = "SELECT id, title, summary, notes, metadata_json FROM content_items WHERE id = ? AND user_id = ?"
            if self.backend_type == BackendType.POSTGRESQL:
                query += " FOR UPDATE"
            row = self.backend.execute(query, (item_id, self.user_id), connection=connection).first
            if not row:
                raise KeyError("content_item_not_found")
            reading_bookmark_store.retire_native(self, connection, item_id)
            existing_tags = self._fetch_tags_for_item_ids([item_id], connection=connection).get(item_id, [])
            self.backend.execute("DELETE FROM content_item_tags WHERE item_id = ?", (item_id,), connection=connection)
            self.backend.execute(
                "DELETE FROM content_item_note_links WHERE user_id = ? AND item_id = ?",
                (self.user_id, item_id), connection=connection,
            )
            self.backend.execute(
                "DELETE FROM reading_highlights WHERE user_id = ? AND item_id = ?",
                (self.user_id, item_id), connection=connection,
            )
            self.backend.execute(
                "DELETE FROM content_items WHERE id = ? AND user_id = ?",
                (item_id, self.user_id), connection=connection,
            )
        with contextlib.suppress(_COLLECTIONS_NONCRITICAL_EXCEPTIONS):
            self._delete_content_fts_entry(
                item_id,
                title=row.get("title"),
                summary=row.get("summary"),
                notes=row.get("notes"),
                tags=existing_tags,
                metadata_json=row.get("metadata_json"),
            )

    def prune_content_items_for_source(
        self,
        *,
        origin: str,
        origin_id: int,
        max_items: int | None = None,
        retention_days: int | None = None,
    ) -> int:
        """Delete oldest content items for a source exceeding retention limits.

        Returns count of deleted items.
        """
        deleted = 0
        if retention_days and retention_days > 0:
            cutoff = (datetime.utcnow() - timedelta(days=retention_days)).isoformat()
            old_ids = [
                int(r["id"])
                for r in self.backend.execute(
                    "SELECT id FROM content_items WHERE user_id = ? AND origin = ? AND origin_id = ? AND created_at < ?",
                    (self.user_id, origin, origin_id, cutoff),
                ).rows
            ]
            for item_id in old_ids:
                with contextlib.suppress(_COLLECTIONS_NONCRITICAL_EXCEPTIONS):
                    self.delete_content_item(item_id)
                    deleted += 1

        if max_items and max_items > 0:
            total = int(
                self.backend.execute(
                    "SELECT COUNT(*) AS cnt FROM content_items WHERE user_id = ? AND origin = ? AND origin_id = ?",
                    (self.user_id, origin, origin_id),
                ).scalar or 0
            )
            excess = total - max_items
            if excess > 0:
                excess_ids = [
                    int(r["id"])
                    for r in self.backend.execute(
                        "SELECT id FROM content_items WHERE user_id = ? AND origin = ? AND origin_id = ? ORDER BY created_at ASC LIMIT ?",
                        (self.user_id, origin, origin_id, excess),
                    ).rows
                ]
                for item_id in excess_ids:
                    with contextlib.suppress(_COLLECTIONS_NONCRITICAL_EXCEPTIONS):
                        self.delete_content_item(item_id)
                        deleted += 1
        return deleted

    # ------------------------
    # Reading Saved Searches API
    # ------------------------
    @staticmethod
    def _saved_search_row_from_db(row: dict[str, Any]) -> SavedSearchRow:
        return SavedSearchRow(
            id=int(row.get("id")),
            user_id=str(row.get("user_id") or ""),
            name=str(row.get("name") or ""),
            query_json=str(row.get("query_json") or "{}"),
            sort=row.get("sort"),
            created_at=str(row.get("created_at") or ""),
            updated_at=str(row.get("updated_at") or ""),
        )

    def create_saved_search(
        self,
        *,
        name: str,
        query_json: str,
        sort: str | None = None,
    ) -> SavedSearchRow:
        now = _utcnow_iso()
        q = (
            "INSERT INTO saved_searches (user_id, name, query_json, sort, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)"
        )
        params = (self.user_id, name, query_json, sort, now, now)
        try:
            res = self._execute_insert(q, params)
            new_id = self._extract_lastrowid(res)
            if not new_id:
                raise DatabaseError("Failed to create saved search")
            return self.get_saved_search(int(new_id))
        except DatabaseError as exc:
            if not self._is_unique_violation(exc):
                raise
            existing = self.get_saved_search_by_name(name)
            if existing is None:
                raise
            return existing

    def get_saved_search(self, search_id: int) -> SavedSearchRow:
        row = self.backend.execute(
            "SELECT id, user_id, name, query_json, sort, created_at, updated_at "
            "FROM saved_searches WHERE id = ? AND user_id = ?",
            (search_id, self.user_id),
        ).first
        if not row:
            raise KeyError("saved_search_not_found")
        return self._saved_search_row_from_db(row)

    def get_saved_search_by_name(self, name: str) -> SavedSearchRow | None:
        row = self.backend.execute(
            "SELECT id, user_id, name, query_json, sort, created_at, updated_at "
            "FROM saved_searches WHERE user_id = ? AND name = ?",
            (self.user_id, name),
        ).first
        if not row:
            return None
        return self._saved_search_row_from_db(row)

    def list_saved_searches(self, *, limit: int = 50, offset: int = 0) -> tuple[list[SavedSearchRow], int]:
        count = int(
            self.backend.execute(
                "SELECT COUNT(*) AS cnt FROM saved_searches WHERE user_id = ?",
                (self.user_id,),
            ).scalar or 0
        )
        rows = self.backend.execute(
            "SELECT id, user_id, name, query_json, sort, created_at, updated_at "
            "FROM saved_searches WHERE user_id = ? "
            "ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",
            (self.user_id, limit, offset),
        ).rows
        return [self._saved_search_row_from_db(row) for row in rows], count

    def update_saved_search(self, search_id: int, patch: dict[str, Any]) -> SavedSearchRow:
        if not patch:
            return self.get_saved_search(search_id)
        fields: list[str] = []
        params: list[Any] = []
        for key in ("name", "query_json", "sort"):
            if key in patch:
                fields.append(f"{key} = ?")
                params.append(patch.get(key))
        if not fields:
            return self.get_saved_search(search_id)
        fields.append("updated_at = ?")
        params.append(_utcnow_iso())
        params.extend([search_id, self.user_id])
        q = f"UPDATE saved_searches SET {', '.join(fields)} WHERE id = ? AND user_id = ?"  # nosec B608
        res = self.backend.execute(q, tuple(params))
        if res.rowcount <= 0:
            raise KeyError("saved_search_not_found")
        return self.get_saved_search(search_id)

    def delete_saved_search(self, search_id: int) -> bool:
        res = self.backend.execute(
            "DELETE FROM saved_searches WHERE id = ? AND user_id = ?",
            (search_id, self.user_id),
        )
        return bool(res.rowcount and res.rowcount > 0)

    # ------------------------
    # Reading ↔ Notes Link API
    # ------------------------
    @staticmethod
    def _content_item_note_link_row_from_db(row: dict[str, Any]) -> ContentItemNoteLinkRow:
        return ContentItemNoteLinkRow(
            user_id=str(row.get("user_id") or ""),
            item_id=int(row.get("item_id")),
            note_id=str(row.get("note_id") or ""),
            created_at=str(row.get("created_at") or ""),
        )

    def link_note_to_content_item(self, *, item_id: int, note_id: str) -> ContentItemNoteLinkRow:
        self.get_content_item(item_id)
        now = _utcnow_iso()
        self.backend.execute(
            "INSERT INTO content_item_note_links (user_id, item_id, note_id, created_at) "
            "VALUES (?, ?, ?, ?) ON CONFLICT(user_id, item_id, note_id) DO NOTHING",
            (self.user_id, item_id, note_id, now),
        )
        row = self.backend.execute(
            "SELECT user_id, item_id, note_id, created_at FROM content_item_note_links "
            "WHERE user_id = ? AND item_id = ? AND note_id = ?",
            (self.user_id, item_id, note_id),
        ).first
        if not row:
            raise DatabaseError("Failed to link note to content item")
        return self._content_item_note_link_row_from_db(row)

    def list_note_links_for_content_item(self, item_id: int) -> list[ContentItemNoteLinkRow]:
        self.get_content_item(item_id)
        rows = self.backend.execute(
            "SELECT user_id, item_id, note_id, created_at FROM content_item_note_links "
            "WHERE user_id = ? AND item_id = ? ORDER BY created_at DESC, note_id DESC",
            (self.user_id, item_id),
        ).rows
        return [self._content_item_note_link_row_from_db(row) for row in rows]

    def unlink_note_from_content_item(self, *, item_id: int, note_id: str) -> bool:
        res = self.backend.execute(
            "DELETE FROM content_item_note_links WHERE user_id = ? AND item_id = ? AND note_id = ?",
            (self.user_id, item_id, note_id),
        )
        return bool(res.rowcount and res.rowcount > 0)

    # ------------------------
    # Output Templates API
    # ------------------------
    # The old importer wrote json.dumps to a nullable text column. Match the
    # exact source pair (including literal underscores), allowing JSON whitespace
    # without parsing unrelated, potentially malformed metadata. Apply the same
    # rule before counting, paging, default selection and mutation.
    _OUTPUT_TEMPLATE_SELECT = (
        "SELECT id, user_id, name, type, format, body, description, is_default, created_at, updated_at, metadata_json "
        "FROM output_templates WHERE"
    )
    _OUTPUT_TEMPLATE_SCOPE = (
        "user_id = ? AND (? OR REPLACE(REPLACE(REPLACE(REPLACE(COALESCE(metadata_json, ''), "
        "' ', ''), '\n', ''), '\r', ''), '\t', '') NOT LIKE ? ESCAPE '!')"
    )

    def _output_template_scope(self) -> tuple[str, bool, str]:
        """Keep ownerless imports in place for single-user rollback."""
        local = template_store.collections_seed_source() == "watchlists_templates"
        return self.user_id, local, '%"seeded!_from":"watchlists!_templates"%'

    def list_output_templates(self, q: str | None, limit: int, offset: int) -> tuple[list[OutputTemplateRow], int]:
        where = [self._OUTPUT_TEMPLATE_SCOPE]
        params: list[Any] = list(self._output_template_scope())
        if q:
            where.append("(LOWER(name) LIKE ? OR LOWER(COALESCE(description, '')) LIKE ?)")
            like = f"%{q.lower()}%"
            params.extend([like, like])
        where_sql = " AND ".join(where)

        count_q = f"SELECT COUNT(*) AS cnt FROM output_templates WHERE {where_sql}"  # nosec B608
        total = int(self.backend.execute(count_q, tuple(params)).scalar or 0)

        select_q = " ".join((self._OUTPUT_TEMPLATE_SELECT, where_sql, "ORDER BY created_at DESC LIMIT ? OFFSET ?"))
        rows = self.backend.execute(select_q, tuple(params + [limit, offset])).rows
        mapped = [OutputTemplateRow(**{**r, "is_default": bool(r.get("is_default", 0))}) for r in rows]
        return mapped, total

    def get_default_output_template_by_type(self, type_: str) -> OutputTemplateRow | None:
        q = " ".join((
            self._OUTPUT_TEMPLATE_SELECT, self._OUTPUT_TEMPLATE_SCOPE,
            "AND type = ? AND is_default = TRUE ORDER BY updated_at DESC LIMIT 1",
        ))
        row = self.backend.execute(q, (*self._output_template_scope(), type_)).first
        if not row:
            return None
        row["is_default"] = bool(row.get("is_default", 0))
        return OutputTemplateRow(**row)

    def create_output_template(self, name: str, type_: str, format_: str, body: str, description: str | None, is_default: bool, metadata_json: str | None = None) -> OutputTemplateRow:
        now = _utcnow_iso()
        q = (
            "INSERT INTO output_templates (user_id, name, type, format, body, description, is_default, created_at, updated_at, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        is_default_val = self._coerce_bool_flag(is_default, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        params = (self.user_id, name, type_, format_, body, description, is_default_val, now, now, metadata_json)
        res = self._execute_insert(q, params)
        new_id = self._extract_lastrowid(res)
        if not new_id:
            raise DatabaseError("Failed to create output template")
        return self.get_output_template(new_id)

    def get_output_template(self, template_id: int) -> OutputTemplateRow:
        q = " ".join((
            self._OUTPUT_TEMPLATE_SELECT, self._OUTPUT_TEMPLATE_SCOPE,
            "AND id = ?",
        ))
        row = self.backend.execute(q, (*self._output_template_scope(), template_id)).first
        if not row:
            raise KeyError("template_not_found")
        row["is_default"] = bool(row.get("is_default", 0))
        return OutputTemplateRow(**row)

    def get_output_template_by_name(self, name: str) -> OutputTemplateRow:
        q = " ".join((
            self._OUTPUT_TEMPLATE_SELECT, self._OUTPUT_TEMPLATE_SCOPE,
            "AND name = ?",
        ))
        row = self.backend.execute(q, (*self._output_template_scope(), name)).first
        if not row:
            raise KeyError("template_not_found")
        row["is_default"] = bool(row.get("is_default", 0))
        return OutputTemplateRow(**row)

    def update_output_template(self, template_id: int, patch: dict[str, Any]) -> OutputTemplateRow:
        if not patch:
            return self.get_output_template(template_id)
        fields = []
        params: list[Any] = []
        for key in ("name", "type", "format", "body", "description", "is_default", "metadata_json"):
            if key in patch and patch[key] is not None:
                fields.append(f"{key} = ?")
                val = patch[key]
                if key == "is_default":
                    val = self._coerce_bool_flag(val, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
                params.append(val)
        fields.append("updated_at = ?")
        params.append(_utcnow_iso())
        params.extend((*self._output_template_scope(), template_id))
        q = " ".join((
            f"UPDATE output_templates SET {', '.join(fields)} WHERE",  # nosec B608
            self._OUTPUT_TEMPLATE_SCOPE, "AND id = ?",
        ))
        res = self.backend.execute(q, tuple(params))
        if res.rowcount <= 0:
            raise KeyError("template_not_found")
        return self.get_output_template(template_id)

    def delete_output_template(self, template_id: int) -> bool:
        q = " ".join(("DELETE FROM output_templates WHERE", self._OUTPUT_TEMPLATE_SCOPE, "AND id = ?"))
        res = self.backend.execute(q, (*self._output_template_scope(), template_id))
        return res.rowcount > 0

    # ------------------------
    # Highlights API
    # ------------------------
    def create_highlight(
        self,
        item_id: int,
        quote: str,
        start_offset: int | None,
        end_offset: int | None,
        color: str | None,
        note: str | None,
        anchor_strategy: str = "fuzzy_quote",
        content_hash_ref: str | None = None,
        context_before: str | None = None,
        context_after: str | None = None,
        state: str = "active",
    ) -> HighlightRow:
        self.get_content_item(item_id)
        now = _utcnow_iso()
        q = (
            "INSERT INTO reading_highlights (user_id, item_id, quote, start_offset, end_offset, color, note, created_at, "
            "anchor_strategy, content_hash_ref, context_before, context_after, state) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            self.user_id,
            item_id,
            quote,
            start_offset,
            end_offset,
            color,
            note,
            now,
            anchor_strategy,
            content_hash_ref,
            context_before,
            context_after,
            state,
        )
        with self.transaction() as connection:
            parent_query = "SELECT id FROM content_items WHERE id = ? AND user_id = ? AND origin = 'reading'"
            if self.backend_type == BackendType.POSTGRESQL:
                parent_query += " FOR KEY SHARE"
            if not self.backend.execute(parent_query, (item_id, self.user_id), connection=connection).first:
                raise KeyError("content_item_not_found")
            res = self._execute_insert(q, params, connection=connection)
            new_id = self._extract_lastrowid(res)
            if not new_id:
                raise DatabaseError("Failed to create highlight")
            return self.get_highlight(new_id, connection=connection)

    def list_reading_highlights(
        self, *, page: int = 1, size: int = 20, q: str | None = None, color: str | None = None
    ) -> tuple[list[ReadingListHighlightRow], int]:
        """List the owner's highlights on reading items, in article and original highlight order."""
        source = (
            "FROM reading_highlights h JOIN content_items ci ON ci.id = h.item_id AND ci.user_id = h.user_id "
            "WHERE h.user_id = ? AND ci.origin = 'reading'"
        )
        params = [self.user_id]
        if color:
            source += " AND COALESCE(NULLIF(h.color, ''), 'yellow') = ?"
            params.append(color)
        term = (q or "").strip().lower()
        offset = (page - 1) * size
        with self._read_snapshot() as connection:
            if term:
                if self.backend_type == BackendType.SQLITE:
                    source += " AND INSTR(tldw_unicode_lower(h.quote || ' ' || COALESCE(h.note, '')), ?) > 0"
                else:
                    # PostgreSQL's C locale only lowers ASCII. Prefer the ICU root
                    # locale, then a UTF-8 libc locale on builds without ICU.
                    collations = self.backend.execute(
                        """SELECT to_regcollation('pg_catalog."und-x-icu"') IS NOT NULL AS icu,
                                  to_regcollation('pg_catalog."C.UTF-8"') IS NOT NULL AS c_utf8,
                                  to_regcollation('pg_catalog."C.utf8"') IS NOT NULL AS c_utf8_linux""",
                        connection=connection,
                    ).first
                    if collations is None:
                        raise DatabaseError("Could not determine PostgreSQL highlight search collation")
                    collation = ""
                    if collations["icu"]:
                        collation = ' COLLATE pg_catalog."und-x-icu"'
                    elif collations["c_utf8"]:
                        collation = ' COLLATE pg_catalog."C.UTF-8"'
                    elif collations["c_utf8_linux"]:
                        collation = ' COLLATE pg_catalog."C.utf8"'
                    source += f" AND STRPOS(LOWER((h.quote || ' ' || COALESCE(h.note, '')){collation}), ?) > 0"
                params.append(term)
            total = int(self.backend.execute("SELECT COUNT(*) " + source, tuple(params), connection=connection).scalar)
            if offset >= total:
                return [], total
            rows = self.backend.execute(
                "SELECT h.id, h.user_id, h.item_id, h.quote, h.start_offset, h.end_offset, h.color, h.note, "
                "h.created_at, h.anchor_strategy, h.content_hash_ref, h.context_before, h.context_after, h.state, "
                "COALESCE(NULLIF(ci.title, ''), 'Untitled') AS item_title "
                + source
                + " ORDER BY ci.updated_at DESC, ci.id DESC, h.created_at ASC, h.id ASC LIMIT ? OFFSET ?",
                (*params, size, offset),
                connection=connection,
            ).rows
        return [ReadingListHighlightRow(**row) for row in rows], total

    def list_highlights_by_item(self, item_id: int, *, connection: Any | None = None) -> list[HighlightRow]:
        q = (
            "SELECT id, user_id, item_id, quote, start_offset, end_offset, color, note, created_at, "
            "anchor_strategy, content_hash_ref, context_before, context_after, state "
            "FROM reading_highlights WHERE user_id = ? AND item_id = ? ORDER BY created_at ASC"
        )
        rows = self.backend.execute(q, (self.user_id, item_id), connection=connection).rows
        return [HighlightRow(**row) for row in rows]

    def get_highlight(self, highlight_id: int, *, connection: Any | None = None) -> HighlightRow:
        q = (
            "SELECT id, user_id, item_id, quote, start_offset, end_offset, color, note, created_at, "
            "anchor_strategy, content_hash_ref, context_before, context_after, state "
            "FROM reading_highlights WHERE id = ? AND user_id = ?"
        )
        row = self.backend.execute(q, (highlight_id, self.user_id), connection=connection).first
        if not row:
            raise KeyError("highlight_not_found")
        return HighlightRow(**row)

    def update_highlight(self, highlight_id: int, patch: dict[str, Any]) -> HighlightRow:
        """Apply a patch and return the current highlight to existing storage callers."""
        row, _ = self.update_highlight_with_change(highlight_id, patch)
        return row

    def update_highlight_with_change(self, highlight_id: int, patch: dict[str, Any]) -> tuple[HighlightRow, bool]:
        """Return the owned row and whether this patch changed it, for activity capture."""
        writable = (
            "quote",
            "start_offset",
            "end_offset",
            "color",
            "note",
            "anchor_strategy",
            "content_hash_ref",
            "context_before",
            "context_after",
            "state",
        )
        keys = [key for key in writable if key in patch and (patch[key] is not None or key in ("color", "note"))]
        if keys:
            backend = self.backend
            # SQLite's null-safe comparison works on versions predating IS DISTINCT FROM.
            distinct = "IS NOT" if backend.backend_type == BackendType.SQLITE else "IS DISTINCT FROM"
            assignments = ", ".join(f"{key} = ?" for key in keys)
            differences = " OR ".join(f"{key} {distinct} ?" for key in keys)
            values = tuple(patch[key] for key in keys)
            query = (
                f"UPDATE reading_highlights SET {assignments} WHERE id = ? AND user_id = ? AND ({differences}) "  # nosec B608 -- fixed column and operator allowlists.
                "RETURNING id, user_id, item_id, quote, start_offset, end_offset, color, note, created_at, "
                "anchor_strategy, content_hash_ref, context_before, context_after, state"
            )
            updated = backend.execute(query, (*values, highlight_id, self.user_id, *values)).first
            if updated:
                return HighlightRow(**updated), True
        return self.get_highlight(highlight_id), False

    def delete_highlight(self, highlight_id: int) -> bool:
        q = "DELETE FROM reading_highlights WHERE id = ? AND user_id = ?"
        res = self.backend.execute(q, (highlight_id, self.user_id))
        return res.rowcount > 0

    # ------------------------
    # Maintenance hooks
    # ------------------------
    def mark_highlights_stale_if_content_changed(self, item_id: int, new_content_hash: str | None) -> int:
        """Mark highlights as stale if their stored content_hash_ref doesn't match new hash.

        Returns number of rows updated. Intended to be called by item update pipeline.
        """
        if not new_content_hash:
            return 0
        return self.mark_highlights_stale_on_backend(self.backend, self.user_id, item_id, new_content_hash)

    @staticmethod
    def mark_highlights_stale_on_backend(backend, user_id, item_id, new_content_hash, *, connection=None) -> int:
        """Join an existing Media transaction when its caller owns the content write."""
        q = (
            "UPDATE reading_highlights SET state = 'stale' WHERE user_id = ? AND item_id = ? "
            "AND content_hash_ref IS NOT NULL AND content_hash_ref <> ?"
        )
        res = backend.execute(q, (user_id, item_id, new_content_hash), connection=connection)
        return int(res.rowcount or 0)

    def reanchor_highlights_for_item(
        self,
        item_id: int,
        *,
        content_text: str | None,
        content_hash: str | None,
    ) -> dict[str, int]:
        if not content_text:
            return {"updated": 0, "stale": 0, "skipped": 0}
        resolved_hash = content_hash or hash_text_sha256(content_text)
        if not resolved_hash:
            return {"updated": 0, "stale": 0, "skipped": 0}

        stale = 0
        skipped = 0
        matched = []
        newly_stale = []
        with self.transaction() as connection:
            for highlight in self.list_highlights_by_item(item_id, connection=connection):
                if not highlight.quote:
                    skipped += 1
                    continue
                span = find_highlight_span(
                    content_text, highlight.quote,
                    start_offset=highlight.start_offset, end_offset=highlight.end_offset,
                    context_before=highlight.context_before, context_after=highlight.context_after,
                    anchor_strategy=highlight.anchor_strategy,
                )
                if span is None:
                    if highlight.state != "stale":
                        newly_stale.append((highlight.id, self.user_id, item_id))
                    stale += 1
                    continue
                before, after = build_highlight_context(content_text, *span)
                matched.append((*span, resolved_hash, before, after, highlight.id, self.user_id, item_id))

            if matched:
                self.backend.execute_many(
                    "UPDATE reading_highlights SET start_offset = ?, end_offset = ?, content_hash_ref = ?, "
                    "context_before = ?, context_after = ?, state = 'active' WHERE id = ? AND user_id = ? AND item_id = ?",
                    matched, connection=connection,
                )
            if newly_stale:
                self.backend.execute_many(
                    "UPDATE reading_highlights SET state = 'stale' WHERE id = ? AND user_id = ? AND item_id = ?",
                    newly_stale, connection=connection,
                )
        return {"updated": len(matched), "stale": stale, "skipped": skipped}

    # ------------------------
    # Outputs artifacts API
    # ------------------------
    def resolve_output_storage_path(self, path_value: str | Path) -> str:
        """Resolve and validate output storage paths as relative filenames."""
        try:
            user_id = int(self.user_id)
        except (TypeError, ValueError) as exc:
            logger.error(f"outputs: invalid user id for storage path resolution: {self.user_id}")
            raise InvalidStorageUserIdError("invalid_user_id") from exc
        base_dir = DatabasePaths.get_user_base_directory(user_id) / "outputs"
        try:
            base_resolved = base_dir.resolve(strict=False)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.error(f"outputs: failed to resolve outputs base dir for user {self.user_id}: {exc}")
            raise StorageUnavailableError("storage_unavailable") from exc
        return normalize_output_storage_filename(
            storage_path=path_value,
            allow_absolute=False,
            reject_relative_with_separators=True,
            base_resolved=base_resolved,
            check_relative_containment=True,
            log_message=logger.warning,
            log_prefix="outputs",
        )

    def resolve_temp_output_storage_path(self, path_value: str | Path) -> str:
        """Resolve and validate transient output storage paths as relative filenames."""
        try:
            user_id = int(self.user_id)
        except (TypeError, ValueError) as exc:
            logger.error("temp outputs: invalid storage owner")
            raise InvalidStorageUserIdError("invalid_user_id") from exc
        base_dir = DatabasePaths.get_user_temp_outputs_dir(user_id)
        try:
            base_resolved = base_dir.resolve(strict=False)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.bind(error_type=type(exc).__name__).error("temp outputs: failed to resolve outputs base dir")
            raise StorageUnavailableError("storage_unavailable") from exc
        return normalize_output_storage_filename(
            storage_path=path_value,
            allow_absolute=False,
            reject_relative_with_separators=True,
            base_resolved=base_resolved,
            check_relative_containment=True,
            log_message=None,
            log_prefix="temp outputs",
        )

    @dataclass
    class OutputArtifactRow:
        id: int
        user_id: str
        job_id: int | None
        run_id: int | None
        type: str
        title: str
        format: str
        storage_path: str
        metadata_json: str | None
        workspace_tag: str | None
        created_at: str
        media_item_id: int | None
        chatbook_path: str | None
        idempotency_key: str | None = None

    def allocate_watchlist_output_version(self, run_id: int) -> int:
        """Reserve a version shared by all outputs generated in one Watchlist request."""
        return allocate_output_version(self.backend, self.user_id, run_id)

    def create_output_artifact(
        self,
        *,
        type_: str,
        title: str,
        format_: str,
        storage_path: str,
        metadata_json: str | None = None,
        workspace_tag: str | None = None,
        job_id: int | None = None,
        run_id: int | None = None,
        media_item_id: int | None = None,
        chatbook_path: str | None = None,
        retention_until: str | None = None,
        idempotency_key: str | None = None,
        disambiguate_title: bool = False,
        connection: Any | None = None,
    ) -> CollectionsDatabase.OutputArtifactRow:
        now = _utcnow_iso()
        resolved_storage_path = self.resolve_output_storage_path(storage_path)
        normalized_idempotency_key = str(idempotency_key or "").strip() or None
        q = (
            "INSERT INTO outputs (user_id, job_id, run_id, type, title, format, storage_path, metadata_json, workspace_tag, created_at, media_item_id, chatbook_path, deleted, deleted_at, retention_until, idempotency_key) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?, ?)"
        )
        if normalized_idempotency_key is not None:
            predicate = "deleted = FALSE" if self.backend.backend_type == BackendType.POSTGRESQL else "deleted = 0"
            q += f" ON CONFLICT (user_id, idempotency_key) WHERE idempotency_key IS NOT NULL AND {predicate} DO NOTHING"

        def insert(display_title: str) -> CollectionsDatabase.OutputArtifactRow:
            params = (
                self.user_id,
                job_id,
                run_id,
                type_,
                display_title,
                format_,
                resolved_storage_path,
                metadata_json,
                workspace_tag,
                now,
                media_item_id,
                chatbook_path,
                retention_until,
                normalized_idempotency_key,
            )
            result = self.backend.execute(
                q + " RETURNING id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, "
                "workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key",
                params, connection=connection,
            )
            if result.first is not None:
                return CollectionsDatabase.OutputArtifactRow(**result.first)
            if normalized_idempotency_key is None:
                raise DatabaseError("Failed to create output artifact")
            return self.get_output_artifact_by_idempotency_key(normalized_idempotency_key, connection=connection)

        try:
            return insert(title)
        except UniqueConstraintError as exc:
            if not disambiguate_title:
                raise
            # By-name downloads keep their original exact match. Distinct publications can coexist.
            try:
                self.get_output_artifact_by_title(title, format_, connection=connection)
            except KeyError:
                raise exc from None
            return insert(f"{title} ({uuid4().hex[:12]})")

    def get_output_artifact_by_idempotency_key(
        self,
        idempotency_key: str,
        *,
        include_deleted: bool = False,
        connection: Any | None = None,
    ) -> CollectionsDatabase.OutputArtifactRow:
        """Return the output created for a stable logical operation key."""
        key = str(idempotency_key or "").strip()
        if not key:
            raise KeyError("output_not_found")
        deleted_clause = "" if include_deleted else " AND deleted = 0"
        row = self.backend.execute(
            "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, "
            "metadata_json, workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "
            f"FROM outputs WHERE user_id = ? AND idempotency_key = ?{deleted_clause}",  # nosec B608
            (self.user_id, key), connection=connection,
        ).first
        if not row:
            raise KeyError("output_not_found")
        return CollectionsDatabase.OutputArtifactRow(**row)

    def get_removed_presentation_render_token(self, key: str, legacy_key: str | None = None) -> str | None:
        """Return the removed publication's file token (empty for old filenames), or None for a fresh job."""
        row = self.backend.execute(
            "SELECT file_token FROM removed_presentation_renders WHERE user_id = ? AND render_key IN (?, ?) "
            "ORDER BY CASE WHEN render_key = ? THEN 0 ELSE 1 END LIMIT 1",
            (self.user_id, key, legacy_key, key),
        ).first
        return row["file_token"] if row else None

    def update_output_media_item_id(self, output_id: int, media_item_id: int | None) -> CollectionsDatabase.OutputArtifactRow:
        q = "UPDATE outputs SET media_item_id = ? WHERE id = ? AND user_id = ?"
        res = self.backend.execute(q, (media_item_id, output_id, self.user_id))
        if res.rowcount <= 0:
            raise KeyError("output_not_found")
        return self.get_output_artifact(output_id)

    def update_output_artifact_metadata(
        self,
        output_id: int,
        *,
        metadata_json: str | None = None,
        chatbook_path: str | None = None,
        connection: Any = None,
    ) -> CollectionsDatabase.OutputArtifactRow:
        fields: list[str] = []
        params: list[Any] = []
        if metadata_json is not None:
            fields.append("metadata_json = ?")
            params.append(metadata_json)
        if chatbook_path is not None:
            fields.append("chatbook_path = ?")
            params.append(chatbook_path)
        if not fields:
            return self.get_output_artifact(output_id, connection=connection)
        params.extend([output_id, self.user_id])
        q = f"UPDATE outputs SET {', '.join(fields)} WHERE id = ? AND user_id = ? AND deleted = 0"  # nosec B608
        res = self.backend.execute(q, tuple(params), connection=connection)
        if res.rowcount <= 0:
            raise KeyError("output_not_found")
        return self.get_output_artifact(output_id, connection=connection)

    def patch_output_artifact_metadata(
        self, output_id: int, *, updates: dict[str, Any], remove: tuple[str, ...] = (),
        chatbook_path: str | None = None, required_status: str | None = None,
    ) -> CollectionsDatabase.OutputArtifactRow:
        """Merge side effects under the output lock; preserve concurrent deliveries and enrichment."""
        with self.transaction() as conn:
            row = self.get_output_artifact(output_id, connection=conn, for_update=True)
            metadata = json.loads(row.metadata_json or "{}")
            if required_status is not None and metadata.get("enrichment_status") != required_status:
                return row
            for key in remove:
                metadata.pop(key, None)
            metadata.update(updates)
            return self.update_output_artifact_metadata(
                output_id, metadata_json=json.dumps(metadata), chatbook_path=chatbook_path, connection=conn,
            )

    def get_output_artifact(
        self, output_id: int, include_deleted: bool = False, *, connection: Any = None, for_update: bool = False
    ) -> CollectionsDatabase.OutputArtifactRow:
        cond = "id = ? AND user_id = ?" + ("" if include_deleted else " AND deleted = 0")
        q = (
            "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "  # nosec B608
            f"FROM outputs WHERE {cond}"
        )
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            q += " FOR UPDATE"
        row = self.backend.execute(q, (output_id, self.user_id), connection=connection).first
        if not row:
            raise KeyError("output_not_found")
        return CollectionsDatabase.OutputArtifactRow(**row)

    def delete_output_artifact(self, output_id: int, *, hard: bool = False) -> bool:
        with self.transaction() as conn:
            return self._delete_output_in_transaction(output_id, hard=hard, connection=conn)

    def _delete_output_in_transaction(self, output_id: int, *, hard: bool, connection: Any) -> bool:
        candidate = self.backend.execute(
            "SELECT type, deleted FROM outputs WHERE id = ? AND user_id = ?",
            (output_id, self.user_id), connection=connection,
        ).first
        if not candidate:
            return False
        if not candidate["deleted"] and _is_audiobook_output_type(candidate["type"]):
            self.lock_audiobook_usage(connection)
        query = "SELECT id, type, metadata_json, storage_path, deleted FROM outputs WHERE id = ? AND user_id = ?"
        if self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(
            query,
            (output_id, self.user_id), connection=connection,
        ).first
        if not row:
            return False
        deleted_flag = int(row["deleted"] if isinstance(row, dict) else row[4] or 0)
        output_type = row["type"] if isinstance(row, dict) else row[1]
        metadata_json = row["metadata_json"] if isinstance(row, dict) else row[2]
        storage_path = row["storage_path"] if isinstance(row, dict) else row[3]
        should_decrement = deleted_flag == 0 and _is_audiobook_output_type(output_type)
        size_bytes = None
        if should_decrement:
            size_bytes = _extract_output_byte_size(metadata_json)
            if size_bytes is None:
                size_bytes = _resolve_output_size_bytes(self.user_id, storage_path)

        if hard:
            q = "DELETE FROM outputs WHERE id = ? AND user_id = ? AND purge_state IS NULL"
            res = self.backend.execute(q, (output_id, self.user_id), connection=connection)
        else:
            q = "UPDATE outputs SET deleted = 1, deleted_at = ? WHERE id = ? AND user_id = ? AND deleted = 0"
            res = self.backend.execute(q, (_utcnow_iso(), output_id, self.user_id), connection=connection)
        ok = res.rowcount > 0
        if ok and should_decrement and size_bytes:
            self.update_audiobook_output_usage(-size_bytes, connection=connection)
        return ok

    def restore_output_artifact(self, output_id: int) -> bool:
        with self.transaction() as conn:
            candidate = self.backend.execute(
                "SELECT id, type, metadata_json, storage_path, deleted FROM outputs WHERE id = ? AND user_id = ? AND purge_state IS NULL",
                (output_id, self.user_id),
                connection=conn,
            ).first
            if not candidate or int(candidate["deleted"] or 0) == 0:
                return False
            output_type = candidate["type"]
            should_increment = _is_audiobook_output_type(output_type)
            if should_increment:
                self.lock_audiobook_usage(conn)
            size_bytes = None
            if should_increment:
                size_bytes = _extract_output_byte_size(candidate["metadata_json"])
                if size_bytes is None:
                    size_bytes = _resolve_output_size_bytes(self.user_id, candidate["storage_path"])
            res = self.backend.execute(
                "UPDATE outputs SET deleted = 0, deleted_at = NULL WHERE id = ? AND user_id = ? AND deleted = 1 AND purge_state IS NULL",
                (output_id, self.user_id),
                connection=conn,
            )
            ok = res.rowcount > 0
            if ok and should_increment and size_bytes:
                self.update_audiobook_output_usage(size_bytes, connection=conn)
            return ok

    def get_output_artifact_by_title(self, title: str, format_: str | None = None, include_deleted: bool = False, *, connection: Any | None = None) -> CollectionsDatabase.OutputArtifactRow:
        where = ["user_id = ?", "title = ?"]
        params: list[Any] = [self.user_id, title]
        if format_:
            where.append("format = ?")
            params.append(format_)
        if not include_deleted:
            where.append("deleted = 0")
        q = (
            "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "  # nosec B608
            f"FROM outputs WHERE {' AND '.join(where)} ORDER BY created_at DESC LIMIT 1"
        )
        row = self.backend.execute(q, tuple(params), connection=connection).first
        if not row:
            raise KeyError("output_not_found")
        return CollectionsDatabase.OutputArtifactRow(**row)

    def find_subtitle_render(self, title_prefix: str, format_: str) -> OutputArtifactRow | None:
        """Look up one reusable render, including historical unscoped cache titles."""
        row = self.backend.execute(
            "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, "
            "workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "
            "FROM outputs WHERE user_id = ? AND type = 'audiobook_subtitle' AND format = ? AND deleted = 0 "
            "AND (title = ? OR title LIKE ? ESCAPE '^') ORDER BY title LIMIT 1",
            (self.user_id, format_, title_prefix, title_prefix.replace("_", "^_") + "^_%"),
        ).first
        return CollectionsDatabase.OutputArtifactRow(**row) if row else None

    def refresh_subtitle_export(
        self,
        output_id: int,
        *,
        metadata: dict[str, Any],
        retention_until: str | None,
    ) -> None:
        """Renew one live subtitle output and synchronize its destination link in the same transaction."""
        encoded = json.dumps(metadata)
        project = None
        if metadata.get("project_id"):
            try:
                project = self.get_audiobook_project_by_project_id(str(metadata["project_id"]))
            except KeyError:
                # Exports may precede project creation. A retry can attach the link later.
                project = None
        with self.transaction() as conn:
            # Updating first serializes retries before checking for a missing link.
            result = self.backend.execute(
                "UPDATE outputs SET metadata_json = ?, retention_until = COALESCE(?, retention_until) "
                "WHERE id = ? AND user_id = ? AND type = 'audiobook_subtitle' AND deleted = 0",
                (encoded, retention_until, output_id, self.user_id),
                connection=conn,
            )
            if not result.rowcount:
                raise KeyError("output_not_found")
            if project is None:
                return
            updated = self.backend.execute(
                "UPDATE audiobook_artifacts SET metadata_json = ? "
                "WHERE output_id = ? AND project_id = ? AND artifact_type = 'subtitle'",
                (encoded, output_id, project.id),
                connection=conn,
            )
            if not updated.rowcount:
                self.backend.execute(
                    "INSERT INTO audiobook_artifacts (project_id, artifact_type, format, output_id, metadata_json) "
                    "VALUES (?, 'subtitle', ?, ?, ?)",
                    (project.id, metadata["format"], output_id, encoded),
                    connection=conn,
                )

    def list_output_artifacts(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        job_id: int | None = None,
        job_ids: list[int] | None = None,
        run_id: int | None = None,
        type_: str | None = None,
        workspace_tag: str | None = None,
        metadata_origin: str | None = None,
        metadata_presentation_id: str | None = None,
        delivery_status: str | None = None,
        include_deleted: bool = False,
        only_deleted: bool = False,
        connection: Any = None,
    ) -> tuple[list[CollectionsDatabase.OutputArtifactRow], int]:
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if only_deleted:
            where.append("deleted = 1")
        elif not include_deleted:
            where.append("deleted = 0")
        normalized_job_ids: list[int] | None = None
        if job_ids is not None:
            normalized_job_ids = sorted({int(value) for value in job_ids})
            if not normalized_job_ids:
                return [], 0
            if job_id is not None and int(job_id) not in normalized_job_ids:
                return [], 0
        if job_id is not None:
            where.append("job_id = ?")
            params.append(job_id)
        elif normalized_job_ids is not None:
            placeholders = ", ".join(["?"] * len(normalized_job_ids))
            where.append(f"job_id IN ({placeholders})")
            params.extend(normalized_job_ids)
        if run_id is not None:
            where.append("run_id = ?")
            params.append(run_id)
        if type_:
            where.append("type = ?")
            params.append(type_)
        if workspace_tag:
            where.append("workspace_tag = ?")
            params.append(workspace_tag)
        origin_expected: str | None = None
        if metadata_origin:
            origin = str(metadata_origin).strip()
            if origin:
                origin_expected = origin
                where.append("(metadata_json LIKE ? OR metadata_json LIKE ?)")
                params.extend([
                    f'%\"origin\":\"{origin}\"%',
                    f'%\"origin\": \"{origin}\"%',
                ])
        presentation_expected: str | None = None
        if metadata_presentation_id:
            presentation_id = str(metadata_presentation_id).strip()
            if presentation_id:
                presentation_expected = presentation_id
                where.append("(metadata_json LIKE ? OR metadata_json LIKE ?)")
                params.extend([
                    f'%\"presentation_id\":\"{presentation_id}\"%',
                    f'%\"presentation_id\": \"{presentation_id}\"%',
                ])

        target_delivery_statuses = _normalize_output_delivery_status_targets(delivery_status)
        if target_delivery_statuses is not None:
            where.append("metadata_json IS NOT NULL")
            where.append("LOWER(metadata_json) LIKE ?")
            params.append('%"deliveries"%')
            if "unknown" not in target_delivery_statuses:
                status_clauses: list[str] = []
                for status_token in sorted(target_delivery_statuses):
                    status_clauses.append("LOWER(metadata_json) LIKE ? ESCAPE '\\'")
                    params.append(f"%{_escape_output_like_literal(status_token)}%")
                where.append(f"({' OR '.join(status_clauses)})")

            matched_total = 0
            page_ids: list[int] = []
            last_created_at: str | None = None
            last_id: int | None = None
            batch_size = 500
            safe_offset = max(0, int(offset))
            safe_limit = max(0, int(limit))

            while True:
                batch_where = list(where)
                batch_params = list(params)
                if last_created_at is not None and last_id is not None:
                    batch_where.append("(created_at < ? OR (created_at = ? AND id < ?))")
                    batch_params.extend([last_created_at, last_created_at, last_id])
                batch_sql = (
                    "SELECT id, created_at, metadata_json FROM outputs "  # nosec B608
                    f"WHERE {' AND '.join(batch_where)} "
                    "ORDER BY created_at DESC, id DESC LIMIT ?"
                )
                batch_rows = self.backend.execute(
                    batch_sql,
                    tuple(batch_params + [batch_size]),
                    connection=connection,
                ).rows
                if not batch_rows:
                    break
                for row in batch_rows:
                    if _output_metadata_matches_delivery_status(
                        row.get("metadata_json"),
                        target_delivery_statuses,
                        expected_origin=origin_expected,
                        expected_presentation_id=presentation_expected,
                    ):
                        if safe_offset <= matched_total < safe_offset + safe_limit:
                            page_ids.append(int(row["id"]))
                        matched_total += 1
                last_row = batch_rows[-1]
                last_created_at = str(last_row["created_at"])
                last_id = int(last_row["id"])
                if len(batch_rows) < batch_size:
                    break

            if not page_ids:
                return [], matched_total

            rows_by_id: dict[int, CollectionsDatabase.OutputArtifactRow] = {}
            chunk_size = 500
            for idx in range(0, len(page_ids), chunk_size):
                chunk_ids = page_ids[idx : idx + chunk_size]
                placeholders = ", ".join(["?"] * len(chunk_ids))
                sq = (
                    "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "  # nosec B608
                    f"FROM outputs WHERE user_id = ? AND id IN ({placeholders})"
                )
                chunk_rows = self.backend.execute(
                    sq,
                    tuple([self.user_id] + chunk_ids),
                    connection=connection,
                ).rows
                for row in chunk_rows:
                    artifact = CollectionsDatabase.OutputArtifactRow(**row)
                    rows_by_id[int(artifact.id)] = artifact
            ordered = [rows_by_id[row_id] for row_id in page_ids if row_id in rows_by_id]
            return ordered, matched_total

        where_sql = " AND ".join(where)

        cq = f"SELECT COUNT(*) AS cnt FROM outputs WHERE {where_sql}"  # nosec B608
        total = int(self.backend.execute(cq, tuple(params), connection=connection).scalar or 0)
        sq = (
            "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "  # nosec B608
            f"FROM outputs WHERE {where_sql} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(sq, tuple(params + [limit, offset]), connection=connection).rows
        return [CollectionsDatabase.OutputArtifactRow(**row) for row in rows], total

    def list_output_artifacts_by_types(
        self,
        *,
        types: list[str],
        limit: int = 200,
        offset: int = 0,
        include_deleted: bool = False,
        workspace_tag: str | None = None,
    ) -> tuple[list[CollectionsDatabase.OutputArtifactRow], int]:
        if not types:
            return [], 0
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if not include_deleted:
            where.append("deleted = 0")
        placeholders = ", ".join(["?"] * len(types))
        where.append(f"type IN ({placeholders})")
        params.extend(types)
        if workspace_tag:
            where.append("workspace_tag = ?")
            params.append(workspace_tag)
        where_sql = " AND ".join(where)
        cq = f"SELECT COUNT(*) AS cnt FROM outputs WHERE {where_sql}"  # nosec B608
        total = int(self.backend.execute(cq, tuple(params)).scalar or 0)
        sq = (
            "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "  # nosec B608
            f"FROM outputs WHERE {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(sq, tuple(params + [limit, offset])).rows
        return [CollectionsDatabase.OutputArtifactRow(**row) for row in rows], total

    def get_audiobook_output_usage(self) -> int | None:
        row = self.backend.execute(
            "SELECT used_bytes FROM audiobook_output_usage WHERE user_id = ?",
            (self.user_id,),
        ).first
        if not row:
            return None
        value = row["used_bytes"] if isinstance(row, dict) else row[0]
        try:
            return int(value or 0)
        except (TypeError, ValueError):
            return None

    def set_audiobook_output_usage(self, used_bytes: int) -> int:
        value = max(0, int(used_bytes))
        now = _utcnow_iso()
        if self.backend.backend_type == BackendType.POSTGRESQL:
            row = self.backend.execute(
                """
                INSERT INTO audiobook_output_usage (user_id, used_bytes, updated_at)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE
                SET used_bytes = EXCLUDED.used_bytes, updated_at = EXCLUDED.updated_at
                RETURNING used_bytes
                """,
                (self.user_id, value, now),
            ).first
            if row:
                return int(row["used_bytes"] if isinstance(row, dict) else row[0] or 0)
            return value
        self.backend.execute(
            """
            INSERT INTO audiobook_output_usage (user_id, used_bytes, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE
            SET used_bytes = excluded.used_bytes, updated_at = excluded.updated_at
            """,
            (self.user_id, value, now),
        )
        return value

    def update_audiobook_output_usage(self, delta_bytes: int, *, connection: Any | None = None) -> int:
        delta = int(delta_bytes or 0)
        now = _utcnow_iso()
        initial = max(0, delta)
        if self.backend.backend_type == BackendType.POSTGRESQL:
            row = self.backend.execute(
                """
                INSERT INTO audiobook_output_usage (user_id, used_bytes, updated_at)
                VALUES (%s, %s, %s)
                ON CONFLICT (user_id) DO UPDATE
                SET used_bytes = GREATEST(0, audiobook_output_usage.used_bytes + %s),
                    updated_at = EXCLUDED.updated_at
                RETURNING used_bytes
                """,
                (self.user_id, initial, now, delta),
                connection=connection,
            ).first
            if row:
                return int(row["used_bytes"] if isinstance(row, dict) else row[0] or 0)
            return initial
        self.backend.execute(
            """
            INSERT INTO audiobook_output_usage (user_id, used_bytes, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE
            SET used_bytes = MAX(0, audiobook_output_usage.used_bytes + ?),
                updated_at = excluded.updated_at
            """,
            (self.user_id, initial, now, delta),
            connection=connection,
        )
        row = self.backend.execute(
            "SELECT used_bytes FROM audiobook_output_usage WHERE user_id = ?",
            (self.user_id,),
            connection=connection,
        ).first
        if not row:
            return initial
        return int(row["used_bytes"] if isinstance(row, dict) else row[0] or 0)

    def lock_audiobook_usage(self, connection: Any, *, recompute: bool = False) -> int:
        """Serialize owner publications and reconstruct missing historical accounting."""
        created = self.backend.execute(
            "INSERT INTO audiobook_output_usage (user_id, used_bytes, updated_at) VALUES (?, 0, ?) "
            "ON CONFLICT(user_id) DO NOTHING RETURNING used_bytes",
            (self.user_id, _utcnow_iso()), connection=connection,
        ).first
        query = "SELECT used_bytes FROM audiobook_output_usage WHERE user_id = ?"
        if self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(
            query,
            (self.user_id,), connection=connection,
        ).first
        if created is None and not recompute:
            if row is None:
                raise RuntimeError("Audiobook usage record unavailable")
            return int(row["used_bytes"])
        total = 0
        last_id = 0
        while True:
            page = self.backend.execute(
                "SELECT id, storage_path, metadata_json FROM outputs WHERE user_id = ? AND deleted = 0 "
                "AND type IN ('audiobook_audio', 'audiobook_alignment', 'audiobook_subtitle', 'audiobook_package') "
                "AND id > ? ORDER BY id LIMIT 200", (self.user_id, last_id), connection=connection,
            ).rows
            for output in page:
                size = _extract_output_byte_size(output["metadata_json"])
                if size is None:
                    size = _resolve_output_size_bytes(self.user_id, output["storage_path"])
                total += size or 0
                last_id = output["id"]
            if len(page) < 200:
                break
        self.backend.execute(
            "UPDATE audiobook_output_usage SET used_bytes = ?, updated_at = ? WHERE user_id = ?",
            (total, _utcnow_iso(), self.user_id), connection=connection,
        )
        return total

    def recompute_audiobook_output_usage(self) -> int:
        with self.transaction() as conn:
            return self.lock_audiobook_usage(conn, recompute=True)

    def find_audiobook_job_project(self, project_ref: str, job_id: int, job_uuid: str) -> AudiobookProjectRow | None:
        """Find this delivery's project, including old projects with proven output ownership."""
        rows = self.backend.execute(
            "SELECT p.id, p.settings_json, EXISTS(SELECT 1 FROM audiobook_artifacts a "
            "JOIN outputs o ON o.id = a.output_id WHERE a.project_id = p.id AND o.user_id = p.user_id "
            "AND o.job_id = ?) AS owns_output, EXISTS(SELECT 1 FROM audiobook_artifacts a JOIN outputs o "
            "ON o.id = a.output_id WHERE a.project_id = p.id AND o.user_id = p.user_id AND o.job_id IS NOT NULL) "
            "AS bound_output FROM audiobook_projects p "
            "WHERE p.user_id = ? AND p.project_id = ? ORDER BY p.id",
            (job_id, self.user_id, project_ref),
        ).rows
        owned = []
        unbound = []
        for row in rows:
            try:
                settings = json.loads(row["settings_json"] or "{}")
            except (TypeError, ValueError):
                settings = {}
            identity = settings.get("worker_job_uuid") if isinstance(settings, dict) else None
            if identity == job_uuid:
                return self.get_audiobook_project(row["id"])
            if identity is None:
                if row["owns_output"]:
                    owned.append(row["id"])
                elif not row["bound_output"]:
                    unbound.append(row["id"])
        if len(owned) == 1:
            return self.get_audiobook_project(owned[0])
        server_allocated = re.fullmatch(r"abk_[0-9a-f]{12}", project_ref) or project_ref == f"abk_{job_id}"
        if not owned and len(unbound) == 1 and server_allocated:
            # The mounted submission minted this opaque reference before enqueueing.
            return self.get_audiobook_project(unbound[0])
        if owned or unbound:
            raise AudiobookProjectOwnershipConflict("ambiguous historical audiobook job project")
        return None

    def audiobook_job_output_ids(self, project_id: int, job_id: int) -> dict[str, int]:
        """Use project links as replay receipts, including outputs since removed or renamed."""
        rows = self.backend.execute(
            "SELECT a.output_id, a.metadata_json, o.storage_path FROM audiobook_artifacts a "
            "JOIN audiobook_projects p ON p.id = a.project_id "
            "LEFT JOIN outputs o ON o.id = a.output_id AND o.user_id = p.user_id AND o.job_id = ? "
            "WHERE p.id = ? AND p.user_id = ?", (job_id, project_id, self.user_id),
        ).rows
        result = {}
        for row in rows:
            try:
                meta = json.loads(row["metadata_json"] or "{}")
            except (TypeError, ValueError):
                meta = {}
            path = meta.get("worker_output_path") if isinstance(meta, dict) else None
            if path or row["storage_path"]:
                result[path or row["storage_path"]] = row["output_id"]
        return result

    def find_audiobook_output(self, job_id: int, storage_path: str, connection: Any) -> OutputArtifactRow | None:
        """A job-allocated path also identifies active pre-idempotency-key outputs."""
        records = self.backend.execute(
            "SELECT id FROM outputs WHERE user_id = ? AND job_id = ? AND storage_path = ? AND deleted = 0 LIMIT 2",
            (self.user_id, job_id, storage_path), connection=connection,
        ).rows
        if len(records) > 1:
            raise AudiobookProjectOwnershipConflict("ambiguous historical audiobook output")
        return self.get_output_artifact(records[0]["id"], connection=connection) if records else None

    def rename_output_artifact(self, output_id: int, new_title: str, new_storage_path: str | None = None) -> CollectionsDatabase.OutputArtifactRow:
        fields = ["title = ?"]
        params: list[Any] = [new_title]
        if new_storage_path is not None:
            new_storage_path = self.resolve_output_storage_path(new_storage_path)
            fields.append("storage_path = ?")
            params.append(new_storage_path)
        params.extend([output_id, self.user_id])
        q = f"UPDATE outputs SET {', '.join(fields)} WHERE id = ? AND user_id = ? AND deleted = 0"  # nosec B608
        res = self.backend.execute(q, tuple(params))
        if res.rowcount <= 0:
            raise KeyError("output_not_found")
        return self.get_output_artifact(output_id)

    # ------------------------
    # Audiobook voice profiles
    # ------------------------
    def create_audiobook_project(
        self,
        *,
        project_id: str | None,
        title: str | None,
        source_ref: str | None,
        status: str | None,
        settings_json: str | None,
    ) -> AudiobookProjectRow:
        now = _utcnow_iso()
        q = (
            "INSERT INTO audiobook_projects (user_id, project_id, settings_project_key, title, source_ref, status, "
            "settings_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            self.user_id,
            project_id,
            _project_alias_key(_settings_project_id(settings_json)),
            title,
            source_ref,
            status,
            settings_json,
            now,
            now,
        )
        res = self._execute_insert(q, params)
        project_id = self._extract_lastrowid(res)
        if project_id is None:
            raise DatabaseError("audiobook_project_insert_failed")
        return self.get_audiobook_project(project_id)

    def get_audiobook_project(self, project_id: int) -> AudiobookProjectRow:
        q = (
            "SELECT id, user_id, project_id, title, source_ref, status, settings_json, created_at, updated_at "
            "FROM audiobook_projects WHERE id = ? AND user_id = ?"
        )
        row = self.backend.execute(q, (project_id, self.user_id)).first
        if not row:
            raise KeyError("audiobook_project_not_found")
        return AudiobookProjectRow(**row)

    def get_audiobook_project_by_project_id(self, project_id: str) -> AudiobookProjectRow:
        """Prefer a persisted external ID, then the newest matching settings alias for this owner."""
        q = (
            "SELECT id, user_id, project_id, title, source_ref, status, settings_json, created_at, updated_at "
            "FROM audiobook_projects WHERE user_id = ? AND project_id = ? ORDER BY created_at DESC, id DESC LIMIT 1"
        )
        row = self.backend.execute(q, (self.user_id, project_id)).first
        if not row and project_id:
            row = self.backend.execute(
                "SELECT id, user_id, project_id, title, source_ref, status, settings_json, created_at, updated_at "
                "FROM audiobook_projects WHERE user_id = ? AND settings_project_key = ? "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (self.user_id, _project_alias_key(project_id)),
            ).first
            if row and _settings_project_id(row["settings_json"]) != project_id:
                raise KeyError("audiobook_project_not_found")
        if not row:
            raise KeyError("audiobook_project_not_found")
        return AudiobookProjectRow(**row)

    def list_audiobook_projects(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AudiobookProjectRow]:
        q = (
            "SELECT id, user_id, project_id, title, source_ref, status, settings_json, created_at, updated_at "
            "FROM audiobook_projects WHERE user_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(q, (self.user_id, limit, offset)).rows
        return [AudiobookProjectRow(**row) for row in rows]

    def count_audiobook_projects(self) -> int:
        row = self.backend.execute(
            "SELECT COUNT(*) AS total FROM audiobook_projects WHERE user_id = ?",
            (self.user_id,),
        ).first
        return _count_row_total(row)

    def update_audiobook_project_status(
        self,
        project_id: int,
        *,
        status: str,
        settings_json: str | None = None,
    ) -> AudiobookProjectRow:
        fields = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, _utcnow_iso()]
        if settings_json is not None:
            fields.extend(("settings_json = ?", "settings_project_key = ?", "project_id_checked_at = NULL"))
            params.extend((settings_json, _project_alias_key(_settings_project_id(settings_json))))
        params.extend([project_id, self.user_id])
        q = f"UPDATE audiobook_projects SET {', '.join(fields)} WHERE id = ? AND user_id = ?"  # nosec B608
        res = self.backend.execute(q, tuple(params))
        if res.rowcount <= 0:
            raise KeyError("audiobook_project_not_found")
        return self.get_audiobook_project(project_id)

    def create_audiobook_chapter(
        self,
        *,
        project_id: int,
        chapter_index: int,
        title: str | None,
        start_offset: int | None,
        end_offset: int | None,
        voice_profile_id: str | None,
        speed: float | None,
        metadata_json: str | None,
        reuse_existing: bool = False,
    ) -> AudiobookChapterRow:
        if reuse_existing:
            existing = self.backend.execute(
                "SELECT id FROM audiobook_chapters WHERE project_id = ? AND chapter_index = ?",
                (project_id, chapter_index),
            ).first
            if existing:
                return self.get_audiobook_chapter(existing["id"])
        q = (
            "INSERT INTO audiobook_chapters (project_id, chapter_index, title, start_offset, end_offset, "
            "voice_profile_id, speed, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            project_id,
            chapter_index,
            title,
            start_offset,
            end_offset,
            voice_profile_id,
            speed,
            metadata_json,
        )
        res = self._execute_insert(q, params)
        chapter_id = self._extract_lastrowid(res)
        if chapter_id is None:
            raise DatabaseError("audiobook_chapter_insert_failed")
        return self.get_audiobook_chapter(chapter_id)

    def get_audiobook_chapter(self, chapter_id: int) -> AudiobookChapterRow:
        q = (
            "SELECT id, project_id, chapter_index, title, start_offset, end_offset, voice_profile_id, speed, metadata_json "
            "FROM audiobook_chapters WHERE id = ?"
        )
        row = self.backend.execute(q, (chapter_id,)).first
        if not row:
            raise KeyError("audiobook_chapter_not_found")
        return AudiobookChapterRow(**row)

    def list_audiobook_chapters(
        self,
        *,
        project_id: int,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[AudiobookChapterRow]:
        q = (
            "SELECT id, project_id, chapter_index, title, start_offset, end_offset, voice_profile_id, speed, metadata_json "
            "FROM audiobook_chapters WHERE project_id = ? ORDER BY chapter_index ASC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(q, (project_id, limit, offset)).rows
        return [AudiobookChapterRow(**row) for row in rows]

    def create_audiobook_artifact(
        self,
        *,
        project_id: int,
        artifact_type: str,
        format_: str,
        output_id: int,
        metadata_json: str | None,
        connection: Any | None = None,
    ) -> AudiobookArtifactRow:
        q = (
            "INSERT INTO audiobook_artifacts (project_id, artifact_type, format, output_id, metadata_json) "
            "VALUES (?, ?, ?, ?, ?)"
        )
        params = (
            project_id,
            artifact_type,
            format_,
            output_id,
            metadata_json,
        )
        res = self._execute_insert(q, params, connection=connection)
        artifact_id = self._extract_lastrowid(res)
        if artifact_id is None:
            raise DatabaseError("audiobook_artifact_insert_failed")
        return self.get_audiobook_artifact(artifact_id, connection=connection)

    def get_audiobook_artifact(self, artifact_id: int, *, connection: Any | None = None) -> AudiobookArtifactRow:
        q = (
            "SELECT id, project_id, artifact_type, format, output_id, metadata_json "
            "FROM audiobook_artifacts WHERE id = ?"
        )
        row = self.backend.execute(q, (artifact_id,), connection=connection).first
        if not row:
            raise KeyError("audiobook_artifact_not_found")
        return AudiobookArtifactRow(**row)

    def list_audiobook_artifacts(
        self,
        *,
        project_id: int,
        limit: int = 2000,
        offset: int = 0,
    ) -> list[AudiobookArtifactRow]:
        q = (
            "SELECT id, project_id, artifact_type, format, output_id, metadata_json "
            "FROM audiobook_artifacts WHERE project_id = ? ORDER BY id ASC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(q, (project_id, limit, offset)).rows
        return [AudiobookArtifactRow(**row) for row in rows]

    # ------------------------
    # Audio Studio projects API
    # ------------------------
    def _insert_audio_studio_project_row(
        self,
        *,
        project_id: str,
        title: str,
        workflow: str,
        status: str = "draft",
        settings_json: str | None = None,
    ) -> AudioStudioProjectRow:
        _validate_audio_studio_project_status(status)
        now = _utcnow_iso()
        q = (
            "INSERT INTO audio_studio_projects "
            "(user_id, project_id, title, workflow, status, settings_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            self.user_id,
            project_id,
            title,
            workflow,
            status,
            settings_json or "{}",
            now,
            now,
        )
        res = self._execute_insert(q, params)
        row_id = self._extract_lastrowid(res)
        if row_id is None:
            raise DatabaseError("audio_studio_project_insert_failed")
        return self.get_audio_studio_project(row_id, include_archived=True)

    def create_audio_studio_project(
        self,
        *,
        project_id: str,
        title: str,
        workflow: str,
        revision_id: str,
        mutation_kind: str,
        resource_kind: str,
        resource_id: str,
        content_hash: str,
        payload_json: str,
        status: str = "draft",
        settings_json: str | None = None,
    ) -> AudioStudioProjectRow:
        _validate_audio_studio_project_status(status)
        now = _utcnow_iso()
        with self.transaction() as conn:
            res = self._execute_insert(
                "INSERT INTO audio_studio_projects "
                "(user_id, project_id, title, workflow, status, settings_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    self.user_id,
                    project_id,
                    title,
                    workflow,
                    status,
                    settings_json or "{}",
                    now,
                    now,
                ),
                connection=conn,
            )
            row_id = self._extract_lastrowid(res)
            if row_id is None:
                raise DatabaseError("audio_studio_project_insert_failed")
            self._insert_audio_studio_revision(
                project_row_id=row_id,
                revision_id=revision_id,
                parent_revision_id=None,
                mutation_kind=mutation_kind,
                resource_kind=resource_kind,
                resource_id=resource_id,
                content_hash=content_hash,
                payload_json=payload_json,
                connection=conn,
            )
            res = self.backend.execute(
                "UPDATE audio_studio_projects SET current_revision_id = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ? AND deleted = ?",
                (
                    revision_id,
                    now,
                    row_id,
                    self.user_id,
                    self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
                ),
                connection=conn,
            )
            if res.rowcount <= 0:
                raise DatabaseError("audio_studio_project_revision_advance_failed")
            return self._get_audio_studio_project(project_row_id=row_id, include_archived=True, connection=conn)

    def create_audio_studio_project_with_revision(self, **kwargs: Any) -> AudioStudioProjectRow:
        return self.create_audio_studio_project(**kwargs)

    def _get_audio_studio_project(
        self,
        *,
        project_row_id: int,
        include_archived: bool = False,
        connection: Any | None = None,
        for_update: bool = False,
    ) -> AudioStudioProjectRow:
        q = (
            "SELECT id, user_id, project_id, title, workflow, status, settings_json, current_revision_id, "
            "created_at, updated_at, archived_at, deleted, deleted_at, retention_until "
            "FROM audio_studio_projects WHERE id = ? AND user_id = ? AND deleted = ?"
        )
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            q += " FOR UPDATE"
        row = self.backend.execute(
            q,
            (
                project_row_id,
                self.user_id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
            ),
            connection=connection,
        ).first
        if not row or (not include_archived and row.get("archived_at")):
            raise KeyError("audio_studio_project_not_found")
        return AudioStudioProjectRow(**row)

    def get_audio_studio_project(
        self,
        project_row_id: int,
        *,
        include_archived: bool = False,
    ) -> AudioStudioProjectRow:
        return self._get_audio_studio_project(project_row_id=project_row_id, include_archived=include_archived)

    def get_audio_studio_project_snapshot(
        self, project_row_id: int
    ) -> tuple[AudioStudioProjectRow, list[AudioStudioSectionRow], list[AudioStudioTrackRow], list[AudioStudioClipRow]]:
        """Read one owner-bound project and its live resources at the same revision."""
        with self._operation_backend_pin(), self._read_snapshot() as connection:
            project = self._get_audio_studio_project(project_row_id=project_row_id, connection=connection)
            params = (
                project.id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
            )
            sections = self.backend.execute(
                "SELECT id, project_row_id, section_id, workflow, title, body_text, speaker_id, order_index, settings_json, current_revision_id, archived_at, deleted, deleted_at "
                "FROM audio_studio_sections WHERE project_row_id = ? AND deleted = ? AND archived_at IS NULL "
                "ORDER BY order_index, section_id",
                params,
                connection=connection,
            ).rows
            tracks = self.backend.execute(
                "SELECT id, project_row_id, track_id, name, kind, order_index, muted, solo, volume, settings_json, current_revision_id, archived_at, deleted, deleted_at "
                "FROM audio_studio_tracks WHERE project_row_id = ? AND deleted = ? AND archived_at IS NULL "
                "ORDER BY order_index, track_id",
                params,
                connection=connection,
            ).rows
            clips = self.backend.execute(
                "SELECT id, project_row_id, clip_id, section_id, track_id, title, clip_type, start_ms, duration_ms, volume, fade_in_ms, fade_out_ms, muted, artifact_id, settings_json, current_revision_id, archived_at, deleted, deleted_at "
                "FROM audio_studio_clips WHERE project_row_id = ? AND deleted = ? AND archived_at IS NULL "
                "ORDER BY start_ms, clip_id",
                params,
                connection=connection,
            ).rows
            return (
                project,
                [AudioStudioSectionRow(**row) for row in sections],
                [AudioStudioTrackRow(**row) for row in tracks],
                [AudioStudioClipRow(**row) for row in clips],
            )

    def get_audio_studio_project_by_project_id(
        self,
        project_id: str,
        *,
        include_archived: bool = False,
    ) -> AudioStudioProjectRow:
        q = (
            "SELECT id, user_id, project_id, title, workflow, status, settings_json, current_revision_id, "
            "created_at, updated_at, archived_at, deleted, deleted_at, retention_until "
            "FROM audio_studio_projects WHERE user_id = ? AND project_id = ? AND deleted = ?"
        )
        row = self.backend.execute(
            q,
            (
                self.user_id,
                project_id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
            ),
        ).first
        if not row or (not include_archived and row.get("archived_at")):
            raise KeyError("audio_studio_project_not_found")
        return AudioStudioProjectRow(**row)

    def list_audio_studio_projects(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        include_archived: bool = False,
        workflow: str | None = None,
    ) -> list[AudioStudioProjectRow]:
        clauses = ["user_id = ?", "deleted = ?"]
        params: list[Any] = [
            self.user_id,
            self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
        ]
        if workflow:
            clauses.append("workflow = ?")
            params.append(str(workflow))
        if not include_archived:
            clauses.append("archived_at IS NULL")
        params.extend([limit, offset])
        q = (
            "SELECT id, user_id, project_id, title, workflow, status, settings_json, current_revision_id, "
            "created_at, updated_at, archived_at, deleted, deleted_at, retention_until "
            f"FROM audio_studio_projects WHERE {' AND '.join(clauses)} "  # nosec B608
            "ORDER BY updated_at DESC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(q, tuple(params)).rows
        return [AudioStudioProjectRow(**row) for row in rows]

    def _update_audio_studio_project_row(
        self,
        project_row_id: int,
        *,
        title: str | None = None,
        status: str | None = None,
        settings_json: str | None = None,
        current_revision_id: str | None = None,
    ) -> AudioStudioProjectRow:
        _validate_audio_studio_project_status(status)
        self.get_audio_studio_project(project_row_id, include_archived=True)
        fields = ["updated_at = ?"]
        params: list[Any] = [_utcnow_iso()]
        if title is not None:
            fields.append("title = ?")
            params.append(title)
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if settings_json is not None:
            fields.append("settings_json = ?")
            params.append(settings_json)
        if current_revision_id is not None:
            fields.append("current_revision_id = ?")
            params.append(current_revision_id)
        params.extend([project_row_id, self.user_id])
        q = f"UPDATE audio_studio_projects SET {', '.join(fields)} WHERE id = ? AND user_id = ?"  # nosec B608
        res = self.backend.execute(q, tuple(params))
        if res.rowcount <= 0:
            raise KeyError("audio_studio_project_not_found")
        return self.get_audio_studio_project(project_row_id, include_archived=True)

    def _archive_audio_studio_project_row(self, project_row_id: int) -> AudioStudioProjectRow:
        now = _utcnow_iso()
        res = self.backend.execute(
            "UPDATE audio_studio_projects SET status = ?, archived_at = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ? AND deleted = ?",
            (
                "archived",
                now,
                now,
                project_row_id,
                self.user_id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
            ),
        )
        if res.rowcount <= 0:
            raise KeyError("audio_studio_project_not_found")
        return self.get_audio_studio_project(project_row_id, include_archived=True)

    def _insert_audio_studio_revision(
        self,
        *,
        project_row_id: int,
        revision_id: str,
        parent_revision_id: str | None,
        mutation_kind: str,
        resource_kind: str,
        resource_id: str,
        content_hash: str,
        payload_json: str,
        connection: Any | None = None,
    ) -> None:
        now = _utcnow_iso()
        self.backend.execute(
            "INSERT INTO audio_studio_project_revisions "
            "(revision_id, project_row_id, user_id, parent_revision_id, mutation_kind, resource_kind, "
            "resource_id, content_hash, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                revision_id,
                project_row_id,
                self.user_id,
                parent_revision_id,
                mutation_kind,
                resource_kind,
                resource_id,
                content_hash,
                payload_json,
                now,
            ),
            connection=connection,
        )

    def get_audio_studio_revision(self, revision_id: str) -> AudioStudioRevisionRow:
        return self._get_audio_studio_revision(revision_id)

    def _get_audio_studio_revision(self, revision_id: str, *, connection: Any = None) -> AudioStudioRevisionRow:
        row = self.backend.execute(
            "SELECT revision_id, project_row_id, user_id, parent_revision_id, mutation_kind, resource_kind, "
            "resource_id, content_hash, payload_json, created_at "
            "FROM audio_studio_project_revisions WHERE revision_id = ? AND user_id = ?",
            (revision_id, self.user_id), connection=connection,
        ).first
        if not row:
            raise KeyError("audio_studio_revision_not_found")
        return AudioStudioRevisionRow(**row)

    def create_audio_studio_revision(
        self,
        *,
        project_row_id: int,
        revision_id: str,
        parent_revision_id: str | None,
        mutation_kind: str,
        resource_kind: str,
        resource_id: str,
        content_hash: str,
        payload_json: str,
    ) -> AudioStudioRevisionRow:
        """Create a standalone revision only when its parent is the current project revision."""
        if parent_revision_id is None:
            raise ValueError("stale_base_revision")
        with self.transaction() as conn:
            self._conditionally_mutate_audio_studio_project(
                project_row_id=project_row_id,
                base_revision_id=parent_revision_id,
                revision_id=revision_id,
                fields=[],
                connection=conn,
            )
            self._insert_audio_studio_revision(
                project_row_id=project_row_id,
                revision_id=revision_id,
                parent_revision_id=parent_revision_id,
                mutation_kind=mutation_kind,
                resource_kind=resource_kind,
                resource_id=resource_id,
                content_hash=content_hash,
                payload_json=payload_json,
                connection=conn,
            )
            row = self.backend.execute(
                "SELECT revision_id, project_row_id, user_id, parent_revision_id, mutation_kind, resource_kind, "
                "resource_id, content_hash, payload_json, created_at "
                "FROM audio_studio_project_revisions WHERE revision_id = ? AND user_id = ?",
                (revision_id, self.user_id),
                connection=conn,
            ).first
        if not row:
            raise DatabaseError("audio_studio_revision_insert_failed")
        return AudioStudioRevisionRow(**row)

    def _raise_audio_studio_missing_or_stale(
        self,
        *,
        project_row_id: int,
        connection: Any,
    ) -> None:
        try:
            self._get_audio_studio_project(project_row_id=project_row_id, include_archived=False, connection=connection)
        except KeyError:
            raise KeyError("audio_studio_project_not_found") from None
        raise ValueError("stale_base_revision")

    def _conditionally_mutate_audio_studio_project(
        self,
        *,
        project_row_id: int,
        base_revision_id: str,
        revision_id: str,
        fields: list[tuple[str, Any]],
        connection: Any,
    ) -> None:
        now = _utcnow_iso()
        assignments = ["current_revision_id = ?", "updated_at = ?"]
        params: list[Any] = [revision_id, now]
        for column, value in fields:
            assignments.append(f"{column} = ?")
            params.append(value)
        params.extend(
            [
                project_row_id,
                self.user_id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
                base_revision_id,
            ]
        )
        q = (
            f"UPDATE audio_studio_projects SET {', '.join(assignments)} "  # nosec B608
            "WHERE id = ? AND user_id = ? AND deleted = ? AND archived_at IS NULL AND current_revision_id = ?"
        )
        res = self.backend.execute(q, tuple(params), connection=connection)
        if res.rowcount <= 0:
            self._raise_audio_studio_missing_or_stale(project_row_id=project_row_id, connection=connection)

    def mutate_audio_studio_project(
        self,
        *,
        project_row_id: int,
        base_revision_id: str,
        revision_id: str,
        mutation_kind: str,
        resource_kind: str,
        resource_id: str,
        content_hash: str,
        payload_json: str,
        title: str | None = None,
        status: str | None = None,
        settings_json: str | None = None,
    ) -> AudioStudioProjectRow:
        _validate_audio_studio_project_status(status)
        fields: list[tuple[str, Any]] = []
        if title is not None:
            fields.append(("title", title))
        if status is not None:
            fields.append(("status", status))
        if settings_json is not None:
            fields.append(("settings_json", settings_json))
        with self.transaction() as conn:
            self._conditionally_mutate_audio_studio_project(
                project_row_id=project_row_id,
                base_revision_id=base_revision_id,
                revision_id=revision_id,
                fields=fields,
                connection=conn,
            )
            self._insert_audio_studio_revision(
                project_row_id=project_row_id,
                revision_id=revision_id,
                parent_revision_id=base_revision_id,
                mutation_kind=mutation_kind,
                resource_kind=resource_kind,
                resource_id=resource_id,
                content_hash=content_hash,
                payload_json=payload_json,
                connection=conn,
            )
            return self._get_audio_studio_project(project_row_id=project_row_id, include_archived=True, connection=conn)

    def archive_audio_studio_project(
        self,
        *,
        project_row_id: int,
        base_revision_id: str,
        revision_id: str,
        content_hash: str,
        payload_json: str,
    ) -> AudioStudioProjectRow:
        with self.transaction() as conn:
            self._conditionally_mutate_audio_studio_project(
                project_row_id=project_row_id,
                base_revision_id=base_revision_id,
                revision_id=revision_id,
                fields=[("status", "archived"), ("archived_at", _utcnow_iso())],
                connection=conn,
            )
            project = self._get_audio_studio_project(project_row_id=project_row_id, include_archived=True, connection=conn)
            self._insert_audio_studio_revision(
                project_row_id=project_row_id,
                revision_id=revision_id,
                parent_revision_id=base_revision_id,
                mutation_kind="project.archive",
                resource_kind="project",
                resource_id=project.project_id,
                content_hash=content_hash,
                payload_json=payload_json,
                connection=conn,
            )
            return self._get_audio_studio_project(project_row_id=project_row_id, include_archived=True, connection=conn)

    def archive_audio_studio_project_with_revision(self, **kwargs: Any) -> AudioStudioProjectRow:
        return self.archive_audio_studio_project(**kwargs)

    def _require_audio_studio_resource(
        self,
        *,
        table: str,
        id_column: str,
        id_value: str,
        project_row_id: int,
        error: str,
        connection: Any,
    ) -> None:
        deleted = self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        q = (
            f"SELECT 1 FROM {table} "  # nosec B608
            f"WHERE project_row_id = ? AND {id_column} = ? AND deleted = ? AND archived_at IS NULL"
        )
        row = self.backend.execute(q, (project_row_id, id_value, deleted), connection=connection).first
        if not row:
            raise ValueError(error)

    def _assert_audio_studio_base_revision(self, project_row_id: int, base_revision_id: str) -> AudioStudioProjectRow:
        project = self.get_audio_studio_project(project_row_id, include_archived=True)
        if project.current_revision_id != base_revision_id:
            raise ValueError("stale_base_revision")
        return project

    def _upsert_audio_studio_section_row(
        self,
        *,
        project_row_id: int,
        section_id: str,
        base_revision_id: str,
        workflow: str,
        title: str | None,
        body_text: str | None,
        speaker_id: str | None,
        order_index: int,
        settings_json: str,
        current_revision_id: str,
    ) -> AudioStudioSectionRow:
        self._assert_audio_studio_base_revision(project_row_id, base_revision_id)
        self.backend.execute(
            "INSERT INTO audio_studio_sections "
            "(project_row_id, section_id, workflow, title, body_text, speaker_id, order_index, settings_json, current_revision_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(project_row_id, section_id) DO UPDATE SET "
            "workflow = excluded.workflow, title = excluded.title, body_text = excluded.body_text, "
            "speaker_id = excluded.speaker_id, order_index = excluded.order_index, settings_json = excluded.settings_json, "
            "current_revision_id = excluded.current_revision_id, archived_at = NULL, deleted = ?, deleted_at = NULL",
            (
                project_row_id,
                section_id,
                workflow,
                title,
                body_text,
                speaker_id,
                order_index,
                settings_json or "{}",
                current_revision_id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
            ),
        )
        self._update_audio_studio_project_row(project_row_id, current_revision_id=current_revision_id)
        row = self.backend.execute(
            "SELECT id, project_row_id, section_id, workflow, title, body_text, speaker_id, order_index, "
            "settings_json, current_revision_id, archived_at, deleted, deleted_at "
            "FROM audio_studio_sections WHERE project_row_id = ? AND section_id = ?",
            (project_row_id, section_id),
        ).first
        if not row:
            raise DatabaseError("audio_studio_section_upsert_failed")
        return AudioStudioSectionRow(**row)

    def _upsert_audio_studio_track_row(
        self,
        *,
        project_row_id: int,
        track_id: str,
        base_revision_id: str,
        name: str,
        kind: str,
        order_index: int,
        muted: bool,
        solo: bool,
        volume: float,
        settings_json: str,
        current_revision_id: str,
    ) -> AudioStudioTrackRow:
        self._assert_audio_studio_base_revision(project_row_id, base_revision_id)
        postgres = self.backend.backend_type == BackendType.POSTGRESQL
        self.backend.execute(
            "INSERT INTO audio_studio_tracks "
            "(project_row_id, track_id, name, kind, order_index, muted, solo, volume, settings_json, current_revision_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(project_row_id, track_id) DO UPDATE SET "
            "name = excluded.name, kind = excluded.kind, order_index = excluded.order_index, muted = excluded.muted, "
            "solo = excluded.solo, volume = excluded.volume, settings_json = excluded.settings_json, "
            "current_revision_id = excluded.current_revision_id, archived_at = NULL, deleted = ?, deleted_at = NULL",
            (
                project_row_id,
                track_id,
                name,
                kind,
                order_index,
                self._coerce_bool_flag(muted, postgres=postgres),
                self._coerce_bool_flag(solo, postgres=postgres),
                volume,
                settings_json or "{}",
                current_revision_id,
                self._coerce_bool_flag(False, postgres=postgres),
            ),
        )
        self._update_audio_studio_project_row(project_row_id, current_revision_id=current_revision_id)
        row = self.backend.execute(
            "SELECT id, project_row_id, track_id, name, kind, order_index, muted, solo, volume, "
            "settings_json, current_revision_id, archived_at, deleted, deleted_at "
            "FROM audio_studio_tracks WHERE project_row_id = ? AND track_id = ?",
            (project_row_id, track_id),
        ).first
        if not row:
            raise DatabaseError("audio_studio_track_upsert_failed")
        return AudioStudioTrackRow(**row)

    def _upsert_audio_studio_clip_row(
        self,
        *,
        project_row_id: int,
        clip_id: str,
        base_revision_id: str,
        section_id: str | None,
        track_id: str,
        title: str | None,
        clip_type: str,
        start_ms: int,
        duration_ms: int | None,
        volume: float,
        fade_in_ms: int,
        fade_out_ms: int,
        muted: bool,
        artifact_id: str | None,
        settings_json: str,
        current_revision_id: str,
    ) -> AudioStudioClipRow:
        self._assert_audio_studio_base_revision(project_row_id, base_revision_id)
        postgres = self.backend.backend_type == BackendType.POSTGRESQL
        self.backend.execute(
            "INSERT INTO audio_studio_clips "
            "(project_row_id, clip_id, section_id, track_id, title, clip_type, start_ms, duration_ms, volume, "
            "fade_in_ms, fade_out_ms, muted, artifact_id, settings_json, current_revision_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(project_row_id, clip_id) DO UPDATE SET "
            "section_id = excluded.section_id, track_id = excluded.track_id, title = excluded.title, "
            "clip_type = excluded.clip_type, start_ms = excluded.start_ms, duration_ms = excluded.duration_ms, "
            "volume = excluded.volume, fade_in_ms = excluded.fade_in_ms, fade_out_ms = excluded.fade_out_ms, "
            "muted = excluded.muted, artifact_id = excluded.artifact_id, settings_json = excluded.settings_json, "
            "current_revision_id = excluded.current_revision_id, archived_at = NULL, deleted = ?, deleted_at = NULL",
            (
                project_row_id,
                clip_id,
                section_id,
                track_id,
                title,
                clip_type,
                start_ms,
                duration_ms,
                volume,
                fade_in_ms,
                fade_out_ms,
                self._coerce_bool_flag(muted, postgres=postgres),
                artifact_id,
                settings_json or "{}",
                current_revision_id,
                self._coerce_bool_flag(False, postgres=postgres),
            ),
        )
        self._update_audio_studio_project_row(project_row_id, current_revision_id=current_revision_id)
        row = self.backend.execute(
            "SELECT id, project_row_id, clip_id, section_id, track_id, title, clip_type, start_ms, duration_ms, "
            "volume, fade_in_ms, fade_out_ms, muted, artifact_id, settings_json, current_revision_id, "
            "archived_at, deleted, deleted_at FROM audio_studio_clips WHERE project_row_id = ? AND clip_id = ?",
            (project_row_id, clip_id),
        ).first
        if not row:
            raise DatabaseError("audio_studio_clip_upsert_failed")
        return AudioStudioClipRow(**row)

    def get_live_audio_studio_section_text(self, project_row_id: int, section_id: str) -> dict[str, Any] | None:
        """``{"body_text": ...}`` for a live (not deleted) section, or None if there is none."""
        return self.backend.execute(
            "SELECT body_text FROM audio_studio_sections WHERE project_row_id = ? AND section_id = ? AND deleted = ?",
            (
                project_row_id,
                section_id,
                self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
            ),
        ).first

    def _section_audio_snapshot(
        self, project_row_id: int, section_id: str, connection: Any, *, for_update: bool = False,
    ) -> AudioStudioSectionAudioSnapshot:
        project = self._get_audio_studio_project(
            project_row_id=project_row_id, include_archived=True, connection=connection, for_update=for_update,
        )
        if project.archived_at is not None and self._section_audio_purged(project.id, connection):
            raise AudioStudioSectionAudioPurged()
        active = self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        row = self.backend.execute(
            "SELECT a.audio_state_version, a.edit_revision_id, a.ready_artifact_id "
            "FROM audio_studio_sections s LEFT JOIN audio_studio_section_audio a "
            "ON a.project_row_id = s.project_row_id AND a.section_id = s.section_id AND a.user_id = ? "
            "WHERE s.project_row_id = ? AND s.section_id = ? AND s.deleted = ? AND s.archived_at IS NULL",
            (project.user_id, project.id, section_id, active), connection=connection,
        ).first
        if row is None or project.workflow not in {"narration", "podcast", "briefing"}:
            raise KeyError("audio_studio_section_not_found")
        head = AudioStudioSectionAudioHead(**row) if row["audio_state_version"] is not None else AudioStudioSectionAudioHead()
        return AudioStudioSectionAudioSnapshot(project, section_id, head)

    def get_audio_studio_section_audio_snapshot(
        self, project_row_id: int, section_id: str,
    ) -> AudioStudioSectionAudioSnapshot:
        """Read the owned section, including a version-zero head on older projects."""
        with self._read_snapshot() as conn:
            return self._section_audio_snapshot(project_row_id, section_id, conn)

    @staticmethod
    def _section_receipt_namespace(project_row_id: int, section_id: str, operation: str) -> str:
        return f"section_audio:{project_row_id}:{section_id}:{operation}"

    def read_audio_studio_section_edit(
        self, project_row_id: int, section_id: str, operation: str | None = None, request_key: str | None = None,
    ) -> AudioStudioStoredSectionEdit:
        """Get current edit and requested receipt under the same owner snapshot."""
        with self._read_snapshot() as conn:
            section = self._section_audio_snapshot(project_row_id, section_id, conn)
            revision = self._get_audio_studio_revision(
                section.head.edit_revision_id, connection=conn,
            ) if section.head.edit_revision_id is not None else None
            receipt = self._get_audio_studio_idempotency_record(
                self._section_receipt_namespace(project_row_id, section_id, operation), request_key, connection=conn,
            ) if operation is not None and request_key is not None else None
            if receipt is not None and receipt.project_row_id != project_row_id:
                raise ValueError("audio_studio_idempotency_conflict")
            return AudioStudioStoredSectionEdit(section, revision, receipt)

    def _section_transaction_receipt(
        self, snapshot: AudioStudioSectionAudioSnapshot, operation: str, key: str, request_hash: str, connection: Any,
    ) -> dict[str, Any] | None:
        receipt = self._get_audio_studio_idempotency_record(
            self._section_receipt_namespace(snapshot.project.id, snapshot.section_id, operation), key,
            connection=connection,
        )
        if receipt is None:
            return None
        if receipt.request_hash != request_hash or receipt.project_row_id != snapshot.project.id:
            raise ValueError("audio_studio_idempotency_conflict")
        response: dict[str, Any] = json.loads(receipt.response_json)
        return response

    def _commit_section_response(
        self, snapshot: AudioStudioSectionAudioSnapshot, operation: str, key: str, request_hash: str,
        result: dict[str, Any], connection: Any,
    ) -> dict[str, Any]:
        return json.loads(self._insert_audio_studio_receipt(
            self._section_receipt_namespace(snapshot.project.id, snapshot.section_id, operation), key,
            snapshot.project.id, request_hash, json.dumps(result, sort_keys=True), _utcnow_iso(), connection,
        ).response_json)

    def _section_source_artifact(
        self, snapshot: AudioStudioSectionAudioSnapshot, artifact_id: str, connection: Any,
    ) -> AudioStudioArtifactRow:
        artifact = self._section_artifact(snapshot.project.id, artifact_id, connection)
        require_audio_studio_section_source(artifact, snapshot.section_id)
        return artifact

    def _promote_section_stage(
        self, snapshot: AudioStudioSectionAudioSnapshot, stage_id: str, revision_id: str,
        artifact_type: str, now: str, connection: Any, *, derived_from_artifact_id: str | None = None,
    ) -> AudioStudioArtifactRow:
        stage = self._get_section_stage(
            snapshot.project.id, snapshot.section_id, stage_id, connection=connection, for_update=True,
        )
        if stage.state == "promoted":
            if stage.artifact_id is None:
                raise ValueError("section_audio_stage_not_uploaded")
            artifact = self._section_artifact(snapshot.project.id, stage.artifact_id, connection)
            if artifact.artifact_type == artifact_type and (
                artifact_type == "section_audio_source" or artifact.source_revision_id == revision_id
            ):
                return artifact
            raise ValueError("section_audio_stage_changed")
        if stage.state in {"retired", "expired"} or stage.expires_at <= now:
            raise ValueError("section_audio_stage_expired")
        if stage.state != "uploaded" or not stage.wav_info_json:
            raise ValueError("section_audio_stage_not_uploaded")
        path = DatabasePaths.resolve_audio_studio_section_audio_dir(snapshot.project.user_id) / f"{stage.stage_id}.wav"
        if path.is_symlink() or not path.is_file() or path.stat().st_size != stage.byte_length:
            raise ValueError("section_audio_artifact_changed")
        artifact_id = f"art_{stage.stage_id}"
        metadata = {"wav_info": json.loads(stage.wav_info_json)}
        if derived_from_artifact_id is not None:
            metadata["derived_from_artifact_id"] = derived_from_artifact_id
        artifact = self._insert_audio_studio_artifact(
            project_row_id=snapshot.project.id, artifact_id=artifact_id, artifact_type=artifact_type,
            provider=None, output_id=None, storage_path=path.name, mime_type="audio/wav", size_bytes=stage.byte_length,
            source_resource_kind="section", source_resource_id=snapshot.section_id, source_revision_id=revision_id,
            content_hash=stage.sha256, metadata_json=json.dumps(metadata, sort_keys=True), connection=connection,
        )
        self.backend.execute(
            "UPDATE audio_studio_section_audio_stages SET state = 'promoted', artifact_id = ? "
            "WHERE stage_id = ? AND user_id = ?",
            (artifact_id, stage_id, self.user_id), connection=connection,
        )
        return artifact

    def _pin_section_generated_sources(
        self, project_row_id: int, hashes: dict[str, str], connection: Any,
    ) -> None:
        if hashes:
            # Generated takes keep their original storage and accounting.
            placeholders = ", ".join("?" for _ in hashes)
            self.backend.execute(
                "INSERT INTO audio_studio_section_source_pins (project_row_id, artifact_id, user_id) "
                "SELECT project_row_id, artifact_id, ? FROM audio_studio_artifacts "  # nosec B608
                f"WHERE project_row_id = ? AND artifact_type = 'generated_audio' AND artifact_id IN ({placeholders}) "
                "ON CONFLICT(project_row_id, artifact_id) DO NOTHING",
                (self.user_id, project_row_id, *hashes), connection=connection,
            )

    def save_audio_studio_section_edit(
        self,
        *,
        project_row_id: int,
        section_id: str,
        edit_id: str,
        expected_version: int,
        request_key: str,
        request_hash: str,
        prepare_manifest: _PrepareSectionManifest,
    ) -> dict[str, Any]:
        """Promote sources, store the immutable edit, advance its head and commit its receipt."""
        from hashlib import sha256

        with self.transaction() as conn:
            snapshot = self._section_audio_snapshot(project_row_id, section_id, conn, for_update=True)
            replay = self._section_transaction_receipt(snapshot, "save_edit", request_key, request_hash, conn)
            if replay is not None:
                return replay
            self._require_live_section_audio(snapshot)
            if snapshot.head.audio_state_version != expected_version:
                raise ValueError("section_audio_stale_version")
            now = _utcnow_iso()

            def stage(stage_id: str) -> AudioStudioSectionStageRow:
                return self._get_section_stage(
                    project_row_id, section_id, stage_id, connection=conn, for_update=True,
                )

            def source(artifact_id: str) -> AudioStudioArtifactRow:
                return self._section_source_artifact(snapshot, artifact_id, conn)

            def promote(stage_id: str, original_id: str | None) -> AudioStudioArtifactRow:
                return self._promote_section_stage(
                    snapshot, stage_id, edit_id, "section_audio_source", now, conn, derived_from_artifact_id=original_id,
                )

            manifest, hashes, sources, frames = prepare_manifest(stage, source, promote, now)
            payload = {
                "manifest": manifest, "source_hashes": hashes, "sources": sources, "frames": frames,
                "observed_project_revision_id": snapshot.project.current_revision_id,
            }
            payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            self._insert_audio_studio_revision(
                project_row_id=project_row_id, revision_id=edit_id, parent_revision_id=snapshot.head.edit_revision_id,
                mutation_kind="section_audio.save", resource_kind="section", resource_id=section_id,
                content_hash=sha256(payload_json.encode()).hexdigest(), payload_json=payload_json, connection=conn,
            )
            version = expected_version + 1
            self.backend.execute(
                "INSERT INTO audio_studio_section_audio "
                "(project_row_id, section_id, user_id, audio_state_version, edit_revision_id) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(project_row_id, section_id) DO UPDATE SET "
                "audio_state_version = excluded.audio_state_version, edit_revision_id = excluded.edit_revision_id",
                (project_row_id, section_id, snapshot.project.user_id, version, edit_id), connection=conn,
            )
            self._pin_section_generated_sources(project_row_id, hashes, conn)
            return self._commit_section_response(snapshot, "save_edit", request_key, request_hash, {
                "edit_id": edit_id, "audio_state_version": version, "manifest": manifest,
            }, conn)

    def publish_audio_studio_section_mix(
        self, *, project_row_id: int, section_id: str, edit_id: str, stage_id: str,
        request_key: str, request_hash: str, format_artifact: Callable[[AudioStudioArtifactRow], dict[str, Any]],
    ) -> dict[str, Any]:
        """Bind an exact-format mix to the locked current edit."""
        with self.transaction() as conn:
            snapshot = self._section_audio_snapshot(project_row_id, section_id, conn, for_update=True)
            replay = self._section_transaction_receipt(snapshot, "publish_mix", request_key, request_hash, conn)
            if replay is not None:
                return replay
            self._require_live_section_audio(snapshot)
            if snapshot.head.edit_revision_id != edit_id:
                raise ValueError("section_audio_stale_edit")
            revision = self._get_audio_studio_revision(edit_id, connection=conn)
            frames = json.loads(revision.payload_json)["frames"]
            stage = self._get_section_stage(project_row_id, section_id, stage_id, connection=conn, for_update=True)
            now = _utcnow_iso()
            if stage.state != "promoted" and (stage.state in {"expired", "retired"} or stage.expires_at <= now):
                raise ValueError("section_audio_stage_expired")
            if not stage.wav_info_json:
                raise ValueError("section_audio_stage_not_uploaded")
            wav = json.loads(stage.wav_info_json)
            if stage.derived_from_json or frames < 1 or (
                wav["sample_rate_hz"], wav["channels"], wav["sample_width_bytes"], wav["frames"],
            ) != (48_000, 2, 2, frames):
                raise ValueError("section_audio_invalid_mix")
            artifact = self._promote_section_stage(snapshot, stage_id, edit_id, "section_audio_mix", now, conn)
            return self._commit_section_response(
                snapshot, "publish_mix", request_key, request_hash, format_artifact(artifact), conn,
            )

    def _ready_audio_artifact(
        self, project_row_id: int, section_id: str, artifact_id: str, connection: Any,
    ) -> AudioStudioArtifactRow:
        artifact = self._section_artifact(project_row_id, artifact_id, connection)
        if artifact.source_resource_id != section_id or not _is_ready_audio_metadata(artifact):
            raise KeyError("section_audio_ready_source_not_found")
        if artifact.artifact_type == "section_audio_mix":
            if artifact.source_revision_id is None:
                raise KeyError("section_audio_ready_source_not_found")
            revision = self._get_audio_studio_revision(artifact.source_revision_id, connection=connection)
            if (
                revision.project_row_id != project_row_id
                or revision.resource_kind != "section"
                or revision.resource_id != section_id
                or revision.mutation_kind != "section_audio.save"
            ):
                raise KeyError("section_audio_ready_source_not_found")
        return artifact

    def change_audio_studio_section_ready(
        self, *, project_row_id: int, section_id: str, artifact_id: str | None, expected_version: int,
        request_key: str, request_hash: str, allow_new_project: bool,
    ) -> dict[str, Any]:
        """Set an explicit Ready pointer and its receipt under the section write guard."""
        with self.transaction() as conn:
            snapshot = self._section_audio_snapshot(project_row_id, section_id, conn, for_update=True)
            replay = self._section_transaction_receipt(snapshot, "change_ready", request_key, request_hash, conn)
            if replay is not None:
                return replay
            self._require_live_section_audio(snapshot)
            if not allow_new_project and not self._has_audio_studio_section_audio(project_row_id, conn):
                raise KeyError("section_audio_ready_disabled")
            if snapshot.head.audio_state_version != expected_version:
                raise ValueError("section_audio_stale_version")
            if artifact_id is not None:
                artifact = self._ready_audio_artifact(project_row_id, section_id, artifact_id, conn)
                if artifact.artifact_type == "generated_audio":
                    self._pin_section_generated_sources(project_row_id, {artifact_id: artifact.content_hash}, conn)
            version = expected_version + 1
            self.backend.execute(
                "INSERT INTO audio_studio_section_audio "
                "(project_row_id, section_id, user_id, audio_state_version, ready_artifact_id) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(project_row_id, section_id) DO UPDATE SET "
                "audio_state_version = excluded.audio_state_version, ready_artifact_id = excluded.ready_artifact_id",
                (project_row_id, section_id, self.user_id, version, artifact_id), connection=conn,
            )
            return self._commit_section_response(snapshot, "change_ready", request_key, request_hash, {
                "audio_state_version": version, "ready_artifact_id": artifact_id, "edit_id": snapshot.head.edit_revision_id,
            }, conn)

    def get_audio_studio_ready_snapshot(
        self, project_row_id: int, *, allow_new_project: bool,
    ) -> tuple[AudioStudioProjectRow, list[AudioStudioReadySection]]:
        """Read the ordered section and Ready inputs from one consistent owner snapshot."""
        with self._read_snapshot() as conn:
            project = self._get_audio_studio_project(project_row_id=project_row_id, connection=conn)
            if project.workflow not in {"narration", "podcast", "briefing"} or (
                not allow_new_project and not self._has_audio_studio_section_audio(project_row_id, conn)
            ):
                raise KeyError("section_audio_ready_disabled")
            active = self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
            rows = self.backend.execute(
                "SELECT s.*, a.audio_state_version, a.edit_revision_id, a.ready_artifact_id "
                "FROM audio_studio_sections s LEFT JOIN audio_studio_section_audio a "
                "ON a.project_row_id = s.project_row_id AND a.section_id = s.section_id AND a.user_id = ? "
                "WHERE s.project_row_id = ? AND s.deleted = ? AND s.archived_at IS NULL "
                "ORDER BY s.order_index, s.section_id",
                (self.user_id, project_row_id, active), connection=conn,
            ).rows
            review = []
            for row in rows:
                head = AudioStudioSectionAudioHead(
                    row.pop("audio_state_version") or 0, row.pop("edit_revision_id"), row.pop("ready_artifact_id"),
                )
                section = AudioStudioSectionRow(**row)
                ready = None
                if head.ready_artifact_id:
                    with contextlib.suppress(KeyError):
                        ready = self._ready_audio_artifact(project_row_id, section.section_id, head.ready_artifact_id, conn)
                review.append(AudioStudioReadySection(section, head, ready))
            return project, review

    def _has_audio_studio_section_audio(self, project_row_id: int, connection: Any = None) -> bool:
        return self.backend.execute(
            "SELECT 1 FROM audio_studio_section_audio WHERE project_row_id = ? AND user_id = ? LIMIT 1",
            (project_row_id, self.user_id), connection=connection,
        ).first is not None

    def has_audio_studio_section_audio(self, project_row_id: int) -> bool:
        """Check whether the owned project has retained section edits or audio."""
        self.get_audio_studio_project(project_row_id, include_archived=True)
        return self._has_audio_studio_section_audio(project_row_id)

    def _section_audio_purged(self, project_row_id: int, connection: Any = None) -> bool:
        receipt = self._get_audio_studio_idempotency_record(
            "section_audio_purge", str(project_row_id), connection=connection,
        )
        return receipt is not None and receipt.project_row_id == project_row_id

    def is_audio_studio_section_audio_purged(self, project_row_id: int) -> bool:
        """Report if the owned archived project retired its pilot audio."""
        self.get_audio_studio_project(project_row_id, include_archived=True)
        return self._section_audio_purged(project_row_id)

    def _archived_section_audio_allocations(self, project: AudioStudioProjectRow, conn: Any) -> AudioStudioSectionAudioPurge:
        if project.archived_at is None:
            raise ValueError("audio_studio_project_not_archived")
        args = (project.id, self.user_id)
        stages = self.backend.execute(
            "SELECT * FROM audio_studio_section_audio_stages WHERE project_row_id = ? AND user_id = ? "
            "AND state <> 'expired' ORDER BY stage_id", args, connection=conn,
        ).rows
        exports = self.backend.execute(
            "SELECT * FROM audio_studio_ready_export_attempts WHERE project_row_id = ? AND user_id = ? "
            "AND state <> 'expired' ORDER BY attempt_id", args, connection=conn,
        ).rows
        active = self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        artifacts = self.backend.execute(
            "SELECT COUNT(*) AS count FROM audio_studio_artifacts WHERE project_row_id = ? AND deleted = ? "
            "AND artifact_type IN ('section_audio_source', 'section_audio_mix', 'ready_export_wav')",
            (project.id, active), connection=conn,
        ).first
        if artifacts is None:
            raise RuntimeError("Section artifact count unavailable")
        return AudioStudioSectionAudioPurge(
            int(artifacts["count"]),
            [AudioStudioSectionStageRow(**row) for row in stages],
            [AudioStudioReadyExportAttemptRow(**row) for row in exports],
        )

    def inspect_archived_audio_studio_section_audio(self, project_id: str) -> AudioStudioSectionAudioPurge:
        """List one archived project's pending pilot allocations from a consistent snapshot."""
        owned = self.get_audio_studio_project_by_project_id(project_id, include_archived=True)
        with self._read_snapshot() as conn:
            project = self._get_audio_studio_project(project_row_id=owned.id, include_archived=True, connection=conn)
            return self._archived_section_audio_allocations(project, conn)

    def retire_archived_audio_studio_section_audio(self, project_id: str) -> AudioStudioSectionAudioPurge:
        """Tombstone pilot state and retain the original quota identities for cleanup."""
        owned = self.get_audio_studio_project_by_project_id(project_id, include_archived=True)
        with self.transaction() as conn:
            project = self._get_audio_studio_project(
                project_row_id=owned.id, include_archived=True, connection=conn, for_update=True,
            )
            previous = self._archived_section_audio_allocations(project, conn)
            now = _utcnow_iso()
            self._insert_audio_studio_receipt(
                "section_audio_purge", str(project.id), project.id, "archived", "{}", now, conn,
            )
            args = (project.id, self.user_id)
            self.backend.execute(
                "UPDATE audio_studio_section_audio_stages SET state = 'retired' "
                "WHERE project_row_id = ? AND user_id = ? AND state <> 'expired'", args, connection=conn,
            )
            self.backend.execute(
                "UPDATE audio_studio_ready_export_attempts SET state = 'retired' "
                "WHERE project_row_id = ? AND user_id = ? AND state <> 'expired'", args, connection=conn,
            )
            deleted = self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
            self.backend.execute(
                "UPDATE audio_studio_artifacts SET deleted = ?, deleted_at = ?, storage_path = NULL, metadata_json = '{}' "
                "WHERE project_row_id = ? AND artifact_type IN ('section_audio_source', 'section_audio_mix', 'ready_export_wav') "
                "AND deleted_at IS NULL",
                (deleted, now, project.id), connection=conn,
            )
            self.backend.execute(
                "DELETE FROM audio_studio_section_source_pins WHERE project_row_id = ? AND user_id = ?",
                args, connection=conn,
            )
            self.backend.execute(
                "DELETE FROM audio_studio_section_audio WHERE project_row_id = ? AND user_id = ?",
                args, connection=conn,
            )
            self.backend.execute(
                "DELETE FROM audio_studio_project_revisions WHERE project_row_id = ? AND user_id = ? "
                "AND mutation_kind = 'section_audio.save'", args, connection=conn,
            )
            self.backend.execute(
                "UPDATE audio_studio_idempotency_keys SET response_json = '{}', updated_at = ? "
                "WHERE project_row_id = ? AND user_id = ? AND (namespace LIKE ? OR namespace = 'ready_export_output')",
                (now, *args, f"section_audio:{project.id}:%"), connection=conn,
            )
            return previous

    def begin_audio_studio_ready_export_attempt(
        self, *, project_row_id: int, attempt_id: str, user_uuid: str, job_uuid: str, expires_at: str,
    ) -> AudioStudioReadyExportAttemptRow:
        """Register recoverable private files before reserving or writing bytes."""
        if not re.fullmatch(r"[0-9a-f]{32}", attempt_id) or expires_at <= _utcnow_iso():
            raise ValueError("ready_export_invalid_attempt")
        with self.transaction() as conn:
            self._get_audio_studio_project(project_row_id=project_row_id, connection=conn, for_update=True)
            self.backend.execute(
                "INSERT INTO audio_studio_ready_export_attempts "
                "(attempt_id, project_row_id, user_id, user_uuid, job_uuid, expires_at, state) "
                "VALUES (?, ?, ?, ?, ?, ?, 'active')",
                (attempt_id, project_row_id, self.user_id, user_uuid, job_uuid, expires_at), connection=conn,
            )
        return AudioStudioReadyExportAttemptRow(
            attempt_id, project_row_id, self.user_id, user_uuid, job_uuid, expires_at, "active",
        )

    def _ready_export_attempt(
        self, attempt_id: str, connection: Any, *, for_update: bool = False,
    ) -> AudioStudioReadyExportAttemptRow:
        query = "SELECT * FROM audio_studio_ready_export_attempts WHERE attempt_id = ? AND user_id = ?"
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(query, (attempt_id, self.user_id), connection=connection).first
        if row is None:
            raise KeyError("ready_export_attempt_not_found")
        return AudioStudioReadyExportAttemptRow(**row)

    def _ready_export_result(
        self, project_row_id: int, job_uuid: str, connection: Any, *, review_id: str | None = None,
    ) -> AudioStudioArtifactRow | None:
        receipt = self._get_audio_studio_idempotency_record("ready_export_output", job_uuid, connection=connection)
        if receipt is None:
            return None
        if receipt.project_row_id != project_row_id:
            raise KeyError("ready_export_output_not_found")
        if review_id is not None and receipt.request_hash != review_id:
            raise ValueError("ready_export_artifact_changed")
        artifact_id = json.loads(receipt.response_json).get("artifact_id")
        if not artifact_id:
            raise KeyError("ready_export_output_not_found")
        artifact = self._section_artifact(project_row_id, artifact_id, connection)
        if artifact.artifact_type != "ready_export_wav" or artifact.archived_at is not None:
            raise KeyError("ready_export_output_not_found")
        return artifact

    def get_audio_studio_ready_export_result(
        self, *, project_row_id: int, job_uuid: str, review_id: str | None = None,
    ) -> AudioStudioArtifactRow | None:
        """Resolve an owned Job's published file while its artifact is retained."""
        with self._read_snapshot() as conn:
            self._get_audio_studio_project(project_row_id=project_row_id, include_archived=True, connection=conn)
            return self._ready_export_result(project_row_id, job_uuid, conn, review_id=review_id)

    def publish_audio_studio_ready_export(
        self, *, attempt: AudioStudioReadyExportAttemptRow, target_revision_id: str, review_id: str,
        size_bytes: int, content_hash: str, metadata_json: str,
    ) -> AudioStudioArtifactRow:
        """Publish one assembled file and its Job receipt under the live project lock."""
        with self.transaction() as conn:
            project = self._get_audio_studio_project(
                project_row_id=attempt.project_row_id, include_archived=True, connection=conn, for_update=True,
            )
            existing = self._ready_export_result(project.id, attempt.job_uuid, conn, review_id=review_id)
            if existing is not None:
                return existing
            if project.archived_at is not None:
                raise KeyError("audio_studio_project_not_found")
            stored = self._ready_export_attempt(attempt.attempt_id, conn, for_update=True)
            now = _utcnow_iso()
            if stored != attempt or stored.state != "active" or stored.expires_at <= now:
                raise ValueError("ready_export_attempt_inactive")
            revision = self._get_audio_studio_revision(target_revision_id, connection=conn)
            if revision.project_row_id != project.id:
                raise KeyError("audio_studio_revision_not_found")
            name = f"{stored.attempt_id}.wav"
            path = DatabasePaths.resolve_audio_studio_section_audio_dir(project.user_id) / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size_bytes:
                raise ValueError("ready_export_artifact_changed")
            artifact = self._insert_audio_studio_artifact(
                project_row_id=project.id, artifact_id=f"art_{stored.attempt_id}", artifact_type="ready_export_wav",
                provider=None, output_id=None, storage_path=name, mime_type="audio/wav", size_bytes=size_bytes,
                source_resource_kind="export", source_resource_id=stored.job_uuid, source_revision_id=target_revision_id,
                content_hash=content_hash, metadata_json=metadata_json, connection=conn,
            )
            self.backend.execute(
                "UPDATE audio_studio_ready_export_attempts SET state = 'published' WHERE attempt_id = ? AND user_id = ?",
                (stored.attempt_id, self.user_id), connection=conn,
            )
            self._insert_audio_studio_receipt(
                "ready_export_output", stored.job_uuid, project.id, review_id,
                json.dumps({"artifact_id": artifact.artifact_id}), now, conn,
            )
            return artifact

    def list_unpublished_audio_studio_ready_export_attempts(
        self, *, project_row_id: int, job_uuid: str,
    ) -> list[AudioStudioReadyExportAttemptRow]:
        """Find unsettled attempts for the exact owned Job while its worker guard is held."""
        rows = self.backend.execute(
            "SELECT * FROM audio_studio_ready_export_attempts WHERE project_row_id = ? AND user_id = ? "
            "AND job_uuid = ? AND state IN ('active', 'retired')",
            (project_row_id, self.user_id, job_uuid),
        ).rows
        return [AudioStudioReadyExportAttemptRow(**row) for row in rows]

    def list_expired_audio_studio_ready_export_attempts(
        self, now: str, *, limit: int = 100,
    ) -> list[AudioStudioReadyExportAttemptRow]:
        """Find unconfirmed files and unreleased scratch charges for this owner."""
        rows = self.backend.execute(
            "SELECT * FROM audio_studio_ready_export_attempts WHERE user_id = ? "
            "AND (state IN ('retired', 'published') OR (state = 'active' AND expires_at <= ?)) "
            "ORDER BY expires_at, attempt_id LIMIT ?",
            (self.user_id, now, limit),
        ).rows
        return [AudioStudioReadyExportAttemptRow(**row) for row in rows]

    def retire_audio_studio_ready_export_attempt(
        self, attempt: AudioStudioReadyExportAttemptRow,
    ) -> AudioStudioReadyExportAttemptRow:
        """Prevent an abandoned attempt from publishing before removing its files."""
        with self.transaction() as conn:
            self.backend.execute(
                "UPDATE audio_studio_ready_export_attempts SET state = 'retired' "
                "WHERE attempt_id = ? AND user_id = ? AND state = 'active'",
                (attempt.attempt_id, self.user_id), connection=conn,
            )
            return self._ready_export_attempt(attempt.attempt_id, conn)

    def settle_audio_studio_ready_export_attempt(self, attempt: AudioStudioReadyExportAttemptRow) -> None:
        """Finalize cleanup after file deletion and quota release succeed."""
        self.backend.execute(
            "UPDATE audio_studio_ready_export_attempts "
            "SET state = CASE WHEN state = 'published' THEN 'published_clean' ELSE 'expired' END "
            "WHERE attempt_id = ? AND user_id = ? AND state = ? AND state IN ('published', 'retired')",
            (attempt.attempt_id, self.user_id, attempt.state),
        )

    def begin_audio_studio_section_stage(
        self,
        *,
        project_row_id: int,
        section_id: str,
        stage_id: str,
        user_uuid: str,
        request_key: str,
        byte_length: int,
        sha256: str,
        derived_from_json: str | None,
        expires_at: str,
        now: str,
        owner_budget: int,
    ) -> AudioStudioSectionStageRow:
        """Serialize stage intents per owner before calling the quota authority."""
        with self.transaction() as conn:
            if self.backend.backend_type == BackendType.POSTGRESQL:
                self.backend.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))",
                    ("audio-studio-stage-owner:" + self.user_id,), connection=conn,
                )
            snapshot = self._section_audio_snapshot(project_row_id, section_id, conn, for_update=True)
            row = self.backend.execute(
                "SELECT * FROM audio_studio_section_audio_stages "
                "WHERE user_id = ? AND project_row_id = ? AND section_id = ? AND request_key = ?",
                (self.user_id, project_row_id, section_id, request_key), connection=conn,
            ).first
            if row:
                before = (row["user_uuid"], row["byte_length"], row["sha256"], row["derived_from_json"])
                if before != (user_uuid, byte_length, sha256, derived_from_json):
                    raise ValueError("audio_studio_idempotency_conflict")
                if row["state"] == "promoted" or (row["state"] == "uploaded" and row["expires_at"] > now):
                    return AudioStudioSectionStageRow(**row)
                if row["state"] in {"retired", "expired"} or row["expires_at"] <= now:
                    raise ValueError("section_audio_stage_expired")
                self._require_live_section_audio(snapshot)
                return AudioStudioSectionStageRow(**row)
            self._require_live_section_audio(snapshot)
            if derived_from_json is not None:
                original = json.loads(derived_from_json)
                if "artifact_id" in original:
                    self._section_source_artifact(snapshot, original["artifact_id"], conn)
                else:
                    source = self._get_section_stage(project_row_id, section_id, original["stage_id"], connection=conn)
                    if source.state != "promoted" and (
                        source.state in {"retired", "expired"} or source.expires_at <= now
                    ):
                        raise ValueError("section_audio_stage_expired")
                    if source.state not in {"uploaded", "promoted"}:
                        raise ValueError("section_audio_stage_not_uploaded")
            used = self.backend.execute(
                "SELECT COALESCE(SUM(byte_length), 0) AS used FROM audio_studio_section_audio_stages "
                "WHERE user_id = ? AND (state IN ('pending','reserved','uploaded') "
                "OR (state = 'retired' AND artifact_id IS NULL))",
                (self.user_id,), connection=conn,
            ).first
            if used is None:
                raise RuntimeError("Section staging usage unavailable")
            if int(used["used"]) + byte_length > owner_budget:
                raise ValueError("section_audio_staging_budget")
            stage = AudioStudioSectionStageRow(
                stage_id, project_row_id, section_id, self.user_id, user_uuid, request_key, byte_length,
                sha256, derived_from_json, expires_at, "pending", None, None,
            )
            self.backend.execute(
                "INSERT INTO audio_studio_section_audio_stages "
                "(stage_id, project_row_id, section_id, user_id, user_uuid, request_key, byte_length, "
                "sha256, derived_from_json, expires_at, state) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
                (stage.stage_id, project_row_id, section_id, self.user_id, user_uuid, request_key, byte_length,
                 sha256, derived_from_json, expires_at), connection=conn,
            )
            return stage

    @staticmethod
    def _require_live_section_audio(snapshot: AudioStudioSectionAudioSnapshot) -> None:
        if snapshot.project.archived_at is not None:
            raise KeyError("audio_studio_project_not_found")

    def _get_section_stage(
        self, project_row_id: int, section_id: str, stage_id: str,
        *, connection: Any = None, for_update: bool = False,
    ) -> AudioStudioSectionStageRow:
        query = (
            "SELECT * FROM audio_studio_section_audio_stages "
            "WHERE user_id = ? AND project_row_id = ? AND section_id = ? AND stage_id = ?"
        )
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(
            query, (self.user_id, project_row_id, section_id, stage_id), connection=connection,
        ).first
        if row is None:
            raise KeyError("section_audio_stage_not_found")
        return AudioStudioSectionStageRow(**row)

    def get_audio_studio_section_stage(
        self, project_row_id: int, section_id: str, stage_id: str,
    ) -> AudioStudioSectionStageRow:
        """Read a stage belonging to the supplied project and section."""
        return self._get_section_stage(project_row_id, section_id, stage_id)

    def discard_denied_audio_studio_section_stage(self, stage: AudioStudioSectionStageRow) -> None:
        """Drop an unacknowledged intent after quota definitively denied it under the file guard."""
        self.backend.execute(
            "DELETE FROM audio_studio_section_audio_stages "
            "WHERE stage_id = ? AND project_row_id = ? AND section_id = ? AND user_id = ? AND state = 'pending'",
            (stage.stage_id, stage.project_row_id, stage.section_id, self.user_id),
        )

    def advance_audio_studio_section_stage(
        self, stage: AudioStudioSectionStageRow, state: str, *, wav_info_json: str | None = None,
    ) -> AudioStudioSectionStageRow:
        """Commit one stage transition from the version read under its file guard."""
        with self.transaction() as conn:
            if state in {"reserved", "uploaded"}:
                snapshot = self._section_audio_snapshot(stage.project_row_id, stage.section_id, conn, for_update=True)
                self._require_live_section_audio(snapshot)
            previous = {"reserved": "pending", "uploaded": "reserved", "expired": "retired"}.get(state)
            if previous != stage.state:
                raise ValueError("section_audio_stage_changed")
            row = self.backend.execute(
                "UPDATE audio_studio_section_audio_stages SET state = ?, wav_info_json = ? "
                "WHERE stage_id = ? AND project_row_id = ? AND section_id = ? AND user_id = ? AND state = ? RETURNING *",
                (state, wav_info_json, stage.stage_id, stage.project_row_id, stage.section_id, self.user_id, previous),
                connection=conn,
            ).first
            if row is None:
                raise ValueError("section_audio_stage_changed")
            return AudioStudioSectionStageRow(**row)

    def list_expired_audio_studio_section_stages(self, now: str) -> list[AudioStudioSectionStageRow]:
        """Find one bounded owner page of stages eligible for cleanup."""
        rows = self.backend.execute(
            "SELECT * FROM audio_studio_section_audio_stages "
            "WHERE user_id = ? AND (state = 'retired' OR (state IN ('pending','reserved','uploaded') AND expires_at <= ?)) "
            "ORDER BY expires_at, stage_id LIMIT 64",
            (self.user_id, now),
        ).rows
        return [AudioStudioSectionStageRow(**row) for row in rows]

    def retire_audio_studio_section_stage(
        self, stage: AudioStudioSectionStageRow, now: str,
    ) -> AudioStudioSectionStageRow | None:
        """Make expiry terminal before unlinking any bytes or releasing quota."""
        with self.transaction() as conn:
            row = self.backend.execute(
                "UPDATE audio_studio_section_audio_stages SET state = 'retired' "
                "WHERE stage_id = ? AND user_id = ? "
                "AND (state = 'retired' OR (state IN ('pending','reserved','uploaded') AND expires_at <= ?)) RETURNING *",
                (stage.stage_id, self.user_id, now), connection=conn,
            ).first
        return AudioStudioSectionStageRow(**row) if row else None

    def upsert_audio_studio_section(
        self,
        *,
        project_row_id: int,
        section_id: str,
        base_revision_id: str,
        revision_id: str,
        workflow: str,
        title: str | None,
        body_text: str | None,
        speaker_id: str | None,
        order_index: int,
        settings_json: str,
        content_hash: str,
        payload_json: str,
    ) -> AudioStudioSectionRow:
        with self.transaction() as conn:
            self._conditionally_mutate_audio_studio_project(
                project_row_id=project_row_id,
                base_revision_id=base_revision_id,
                revision_id=revision_id,
                fields=[],
                connection=conn,
            )
            deleted = self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
            self.backend.execute(
                "INSERT INTO audio_studio_sections "
                "(project_row_id, section_id, workflow, title, body_text, speaker_id, order_index, settings_json, current_revision_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(project_row_id, section_id) DO UPDATE SET "
                "workflow = excluded.workflow, title = excluded.title, body_text = excluded.body_text, "
                "speaker_id = excluded.speaker_id, order_index = excluded.order_index, settings_json = excluded.settings_json, "
                "current_revision_id = excluded.current_revision_id, archived_at = NULL, deleted = ?, deleted_at = NULL",
                (
                    project_row_id,
                    section_id,
                    workflow,
                    title,
                    body_text,
                    speaker_id,
                    order_index,
                    settings_json or "{}",
                    revision_id,
                    deleted,
                ),
                connection=conn,
            )
            self._insert_audio_studio_revision(
                project_row_id=project_row_id,
                revision_id=revision_id,
                parent_revision_id=base_revision_id,
                mutation_kind="section.upsert",
                resource_kind="section",
                resource_id=section_id,
                content_hash=content_hash,
                payload_json=payload_json,
                connection=conn,
            )
            row = self.backend.execute(
                "SELECT id, project_row_id, section_id, workflow, title, body_text, speaker_id, order_index, "
                "settings_json, current_revision_id, archived_at, deleted, deleted_at "
                "FROM audio_studio_sections WHERE project_row_id = ? AND section_id = ?",
                (project_row_id, section_id),
                connection=conn,
            ).first
            if not row:
                raise DatabaseError("audio_studio_section_upsert_failed")
            return AudioStudioSectionRow(**row)

    def upsert_audio_studio_section_with_revision(self, **kwargs: Any) -> AudioStudioSectionRow:
        return self.upsert_audio_studio_section(**kwargs)

    def upsert_audio_studio_track(
        self,
        *,
        project_row_id: int,
        track_id: str,
        base_revision_id: str,
        revision_id: str,
        name: str,
        kind: str,
        order_index: int,
        muted: bool,
        solo: bool,
        volume: float,
        settings_json: str,
        content_hash: str,
        payload_json: str,
    ) -> AudioStudioTrackRow:
        with self.transaction() as conn:
            self._conditionally_mutate_audio_studio_project(
                project_row_id=project_row_id,
                base_revision_id=base_revision_id,
                revision_id=revision_id,
                fields=[],
                connection=conn,
            )
            postgres = self.backend.backend_type == BackendType.POSTGRESQL
            deleted = self._coerce_bool_flag(False, postgres=postgres)
            self.backend.execute(
                "INSERT INTO audio_studio_tracks "
                "(project_row_id, track_id, name, kind, order_index, muted, solo, volume, settings_json, current_revision_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(project_row_id, track_id) DO UPDATE SET "
                "name = excluded.name, kind = excluded.kind, order_index = excluded.order_index, muted = excluded.muted, "
                "solo = excluded.solo, volume = excluded.volume, settings_json = excluded.settings_json, "
                "current_revision_id = excluded.current_revision_id, archived_at = NULL, deleted = ?, deleted_at = NULL",
                (
                    project_row_id,
                    track_id,
                    name,
                    kind,
                    order_index,
                    self._coerce_bool_flag(muted, postgres=postgres),
                    self._coerce_bool_flag(solo, postgres=postgres),
                    volume,
                    settings_json or "{}",
                    revision_id,
                    deleted,
                ),
                connection=conn,
            )
            self._insert_audio_studio_revision(
                project_row_id=project_row_id,
                revision_id=revision_id,
                parent_revision_id=base_revision_id,
                mutation_kind="track.upsert",
                resource_kind="track",
                resource_id=track_id,
                content_hash=content_hash,
                payload_json=payload_json,
                connection=conn,
            )
            row = self.backend.execute(
                "SELECT id, project_row_id, track_id, name, kind, order_index, muted, solo, volume, "
                "settings_json, current_revision_id, archived_at, deleted, deleted_at "
                "FROM audio_studio_tracks WHERE project_row_id = ? AND track_id = ?",
                (project_row_id, track_id),
                connection=conn,
            ).first
            if not row:
                raise DatabaseError("audio_studio_track_upsert_failed")
            return AudioStudioTrackRow(**row)

    def upsert_audio_studio_track_with_revision(self, **kwargs: Any) -> AudioStudioTrackRow:
        return self.upsert_audio_studio_track(**kwargs)

    def upsert_audio_studio_clip(
        self,
        *,
        project_row_id: int,
        clip_id: str,
        base_revision_id: str,
        revision_id: str,
        section_id: str | None,
        track_id: str,
        title: str | None,
        clip_type: str,
        start_ms: int,
        duration_ms: int | None,
        volume: float,
        fade_in_ms: int,
        fade_out_ms: int,
        muted: bool,
        artifact_id: str | None,
        settings_json: str,
        content_hash: str,
        payload_json: str,
    ) -> AudioStudioClipRow:
        with self.transaction() as conn:
            self._conditionally_mutate_audio_studio_project(
                project_row_id=project_row_id,
                base_revision_id=base_revision_id,
                revision_id=revision_id,
                fields=[],
                connection=conn,
            )
            self._require_audio_studio_resource(
                table="audio_studio_tracks",
                id_column="track_id",
                id_value=track_id,
                project_row_id=project_row_id,
                error="audio_studio_track_not_found",
                connection=conn,
            )
            if section_id is not None:
                self._require_audio_studio_resource(
                    table="audio_studio_sections",
                    id_column="section_id",
                    id_value=section_id,
                    project_row_id=project_row_id,
                    error="audio_studio_section_not_found",
                    connection=conn,
                )
            if artifact_id is not None:
                self._require_audio_studio_resource(
                    table="audio_studio_artifacts",
                    id_column="artifact_id",
                    id_value=artifact_id,
                    project_row_id=project_row_id,
                    error="audio_studio_artifact_not_found",
                    connection=conn,
                )
            postgres = self.backend.backend_type == BackendType.POSTGRESQL
            deleted = self._coerce_bool_flag(False, postgres=postgres)
            self.backend.execute(
                "INSERT INTO audio_studio_clips "
                "(project_row_id, clip_id, section_id, track_id, title, clip_type, start_ms, duration_ms, volume, "
                "fade_in_ms, fade_out_ms, muted, artifact_id, settings_json, current_revision_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(project_row_id, clip_id) DO UPDATE SET "
                "section_id = excluded.section_id, track_id = excluded.track_id, title = excluded.title, "
                "clip_type = excluded.clip_type, start_ms = excluded.start_ms, duration_ms = excluded.duration_ms, "
                "volume = excluded.volume, fade_in_ms = excluded.fade_in_ms, fade_out_ms = excluded.fade_out_ms, "
                "muted = excluded.muted, artifact_id = excluded.artifact_id, settings_json = excluded.settings_json, "
                "current_revision_id = excluded.current_revision_id, archived_at = NULL, deleted = ?, deleted_at = NULL",
                (
                    project_row_id,
                    clip_id,
                    section_id,
                    track_id,
                    title,
                    clip_type,
                    start_ms,
                    duration_ms,
                    volume,
                    fade_in_ms,
                    fade_out_ms,
                    self._coerce_bool_flag(muted, postgres=postgres),
                    artifact_id,
                    settings_json or "{}",
                    revision_id,
                    deleted,
                ),
                connection=conn,
            )
            self._insert_audio_studio_revision(
                project_row_id=project_row_id,
                revision_id=revision_id,
                parent_revision_id=base_revision_id,
                mutation_kind="clip.upsert",
                resource_kind="clip",
                resource_id=clip_id,
                content_hash=content_hash,
                payload_json=payload_json,
                connection=conn,
            )
            row = self.backend.execute(
                "SELECT id, project_row_id, clip_id, section_id, track_id, title, clip_type, start_ms, duration_ms, "
                "volume, fade_in_ms, fade_out_ms, muted, artifact_id, settings_json, current_revision_id, "
                "archived_at, deleted, deleted_at FROM audio_studio_clips WHERE project_row_id = ? AND clip_id = ?",
                (project_row_id, clip_id),
                connection=conn,
            ).first
            if not row:
                raise DatabaseError("audio_studio_clip_upsert_failed")
            return AudioStudioClipRow(**row)

    def upsert_audio_studio_clip_with_revision(self, **kwargs: Any) -> AudioStudioClipRow:
        return self.upsert_audio_studio_clip(**kwargs)

    def create_audio_studio_artifact(
        self,
        *,
        project_row_id: int,
        artifact_id: str,
        artifact_type: str,
        provider: str | None,
        output_id: int | None,
        storage_path: str | None,
        mime_type: str | None,
        size_bytes: int | None,
        source_resource_kind: str | None,
        source_resource_id: str | None,
        source_revision_id: str | None,
        content_hash: str,
        metadata_json: str,
    ) -> AudioStudioArtifactRow:
        with self.transaction() as conn:
            self._get_audio_studio_project(project_row_id=project_row_id, include_archived=True, connection=conn)
            return self._insert_audio_studio_artifact(
                project_row_id=project_row_id, artifact_id=artifact_id, artifact_type=artifact_type,
                provider=provider, output_id=output_id, storage_path=storage_path, mime_type=mime_type,
                size_bytes=size_bytes, source_resource_kind=source_resource_kind, source_resource_id=source_resource_id,
                source_revision_id=source_revision_id, content_hash=content_hash, metadata_json=metadata_json,
                connection=conn,
            )

    def _insert_audio_studio_artifact(
        self,
        *,
        project_row_id: int,
        artifact_id: str,
        artifact_type: str,
        provider: str | None,
        output_id: int | None,
        storage_path: str | None,
        mime_type: str | None,
        size_bytes: int | None,
        source_resource_kind: str | None,
        source_resource_id: str | None,
        source_revision_id: str | None,
        content_hash: str,
        metadata_json: str,
        connection: Any,
    ) -> AudioStudioArtifactRow:
        now = _utcnow_iso()
        row = self.backend.execute(
            "INSERT INTO audio_studio_artifacts "
            "(project_row_id, artifact_id, artifact_type, provider, output_id, storage_path, mime_type, size_bytes, "
            "source_resource_kind, source_resource_id, source_revision_id, content_hash, metadata_json, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "RETURNING id, project_row_id, artifact_id, artifact_type, provider, output_id, storage_path, mime_type, "
            "size_bytes, source_resource_kind, source_resource_id, source_revision_id, content_hash, metadata_json, "
            "created_at, archived_at, deleted, deleted_at",
            (
                project_row_id,
                artifact_id,
                artifact_type,
                provider,
                output_id,
                storage_path,
                mime_type,
                size_bytes,
                source_resource_kind,
                source_resource_id,
                source_revision_id,
                content_hash,
                metadata_json or "{}",
                now,
            ),
            connection=connection,
        ).first
        if not row:
            raise DatabaseError("audio_studio_artifact_insert_failed")
        return AudioStudioArtifactRow(**row)

    def list_audio_studio_artifacts(
        self,
        *,
        project_row_id: int,
        limit: int = 100,
        offset: int = 0,
        artifact_id: str | None = None,
        archived_section_only: bool = False,
    ) -> list[AudioStudioArtifactRow]:
        self.get_audio_studio_project(project_row_id, include_archived=True)
        clauses = ["project_row_id = ?", "deleted = ?"]
        params: list[Any] = [
            project_row_id,
            self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL),
        ]
        if artifact_id is not None:
            clauses.append("artifact_id = ?")
            params.append(artifact_id)
        if archived_section_only:
            clauses.append(
                "(artifact_type IN ('section_audio_source', 'section_audio_mix', 'ready_export_wav') OR EXISTS ("
                "SELECT 1 FROM audio_studio_section_source_pins p WHERE p.project_row_id = audio_studio_artifacts.project_row_id "
                "AND p.artifact_id = audio_studio_artifacts.artifact_id AND p.user_id = ?))"
            )
            params.append(self.user_id)
        params.extend([limit, offset])
        q = (
            "SELECT id, project_row_id, artifact_id, artifact_type, provider, output_id, storage_path, mime_type, "
            "size_bytes, source_resource_kind, source_resource_id, source_revision_id, content_hash, metadata_json, "
            "created_at, archived_at, deleted, deleted_at "
            f"FROM audio_studio_artifacts WHERE {' AND '.join(clauses)} "  # nosec B608
            "ORDER BY created_at DESC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(q, tuple(params)).rows
        return [AudioStudioArtifactRow(**row) for row in rows]

    def is_audio_studio_section_source_pinned(self, project_row_id: int, artifact_id: str) -> bool:
        """Check whether an owned edit references this generated take."""
        return self.backend.execute(
            "SELECT 1 FROM audio_studio_section_source_pins WHERE project_row_id = ? AND artifact_id = ? AND user_id = ?",
            (project_row_id, artifact_id, self.user_id),
        ).first is not None

    def _section_artifact(
        self, project_row_id: int, artifact_id: str, connection: Any,
    ) -> AudioStudioArtifactRow:
        active = self._coerce_bool_flag(False, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        row = self.backend.execute(
            "SELECT * FROM audio_studio_artifacts WHERE project_row_id = ? AND artifact_id = ? AND deleted = ?",
            (project_row_id, artifact_id, active), connection=connection,
        ).first
        if row is None:
            raise KeyError("audio_studio_artifact_not_found")
        return AudioStudioArtifactRow(**row)

    def get_audio_studio_section_artifacts(
        self, project_row_id: int, section_id: str, artifact_ids: set[str],
    ) -> dict[str, AudioStudioArtifactRow]:
        """Resolve exact artifact IDs under a validated section and project."""
        with self._read_snapshot() as conn:
            self._section_audio_snapshot(project_row_id, section_id, conn)
            return {key: self._section_artifact(project_row_id, key, conn) for key in artifact_ids}

    def record_audio_studio_generation_job(
        self,
        *,
        project_row_id: int,
        job_id: str,
        provider: str,
        operation: str,
        target_resource_kind: str,
        target_resource_id: str,
        target_revision_id: str,
        idempotency_key: str | None,
        status: str,
        request_json: str,
        result_json: str | None,
    ) -> AudioStudioGenerationJobRow:
        self.get_audio_studio_project(project_row_id, include_archived=True)
        now = _utcnow_iso()
        self.backend.execute(
            "INSERT INTO audio_studio_generation_jobs "
            "(project_row_id, job_id, provider, operation, target_resource_kind, target_resource_id, "
            "target_revision_id, idempotency_key, status, request_json, result_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                project_row_id,
                job_id,
                provider,
                operation,
                target_resource_kind,
                target_resource_id,
                target_revision_id,
                idempotency_key,
                status,
                request_json,
                result_json,
                now,
                now,
            ),
        )
        row = self.backend.execute(
            "SELECT id, project_row_id, job_id, provider, operation, target_resource_kind, target_resource_id, "
            "target_revision_id, idempotency_key, status, request_json, result_json, created_at, updated_at "
            "FROM audio_studio_generation_jobs WHERE project_row_id = ? AND job_id = ?",
            (project_row_id, job_id),
        ).first
        if not row:
            raise DatabaseError("audio_studio_generation_job_insert_failed")
        return AudioStudioGenerationJobRow(**row)

    def get_audio_studio_generation_job(
        self,
        *,
        project_row_id: int,
        job_id: str,
    ) -> AudioStudioGenerationJobRow:
        self.get_audio_studio_project(project_row_id, include_archived=True)
        row = self.backend.execute(
            "SELECT id, project_row_id, job_id, provider, operation, target_resource_kind, target_resource_id, "
            "target_revision_id, idempotency_key, status, request_json, result_json, created_at, updated_at "
            "FROM audio_studio_generation_jobs WHERE project_row_id = ? AND job_id = ?",
            (project_row_id, job_id),
        ).first
        if not row:
            raise KeyError("audio_studio_generation_job_not_found")
        return AudioStudioGenerationJobRow(**row)

    def list_audio_studio_generation_jobs(
        self,
        *,
        project_row_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AudioStudioGenerationJobRow]:
        self.get_audio_studio_project(project_row_id, include_archived=True)
        rows = self.backend.execute(
            "SELECT id, project_row_id, job_id, provider, operation, target_resource_kind, target_resource_id, "
            "target_revision_id, idempotency_key, status, request_json, result_json, created_at, updated_at "
            "FROM audio_studio_generation_jobs WHERE project_row_id = ? "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (project_row_id, limit, offset),
        ).rows
        return [AudioStudioGenerationJobRow(**row) for row in rows]

    def update_audio_studio_generation_job(
        self,
        *,
        project_row_id: int,
        job_id: str,
        status: str,
        result_json: str | None,
    ) -> AudioStudioGenerationJobRow:
        self.get_audio_studio_project(project_row_id, include_archived=True)
        now = _utcnow_iso()
        self.backend.execute(
            "UPDATE audio_studio_generation_jobs SET status = ?, result_json = ?, updated_at = ? "
            "WHERE project_row_id = ? AND job_id = ?",
            (status, result_json, now, project_row_id, job_id),
        )
        return self.get_audio_studio_generation_job(project_row_id=project_row_id, job_id=job_id)

    def _get_audio_studio_idempotency_record(
        self,
        namespace: str,
        key: str,
        *,
        connection: Any | None = None,
    ) -> AudioStudioIdempotencyRecordRow | None:
        row = self.backend.execute(
            "SELECT namespace, key, user_id, project_row_id, request_hash, response_json, created_at, updated_at "
            "FROM audio_studio_idempotency_keys WHERE namespace = ? AND key = ? AND user_id = ?",
            (namespace, key, self.user_id),
            connection=connection,
        ).first
        return AudioStudioIdempotencyRecordRow(**row) if row else None

    def get_audio_studio_idempotency_record(
        self,
        namespace: str,
        key: str,
    ) -> AudioStudioIdempotencyRecordRow | None:
        return self._get_audio_studio_idempotency_record(namespace, key)

    def put_audio_studio_idempotency_record(
        self,
        *,
        namespace: str,
        key: str,
        project_row_id: int | None,
        request_hash: str,
        response_json: str,
    ) -> AudioStudioIdempotencyRecordRow:
        now = _utcnow_iso()
        with self.transaction() as conn:
            if project_row_id is not None:
                self._get_audio_studio_project(project_row_id=project_row_id, include_archived=True, connection=conn)
            return self._insert_audio_studio_receipt(
                namespace, key, project_row_id, request_hash, response_json, now, conn,
            )

    def _insert_audio_studio_receipt(
        self, namespace: str, key: str, project_row_id: int | None, request_hash: str, response_json: str,
        now: str, connection: Any,
    ) -> AudioStudioIdempotencyRecordRow:
        self.backend.execute(
            "INSERT INTO audio_studio_idempotency_keys "
            "(namespace, key, user_id, project_row_id, request_hash, response_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(namespace, key, user_id) DO NOTHING",
            (namespace, key, self.user_id, project_row_id, request_hash, response_json, now, now),
            connection=connection,
        )
        record = self._get_audio_studio_idempotency_record(namespace, key, connection=connection)
        if record is None:
            raise DatabaseError("audio_studio_idempotency_record_upsert_failed")
        if record.request_hash != request_hash:
            raise ValueError("audio_studio_idempotency_conflict")
        if record.project_row_id != project_row_id:
            raise ValueError("audio_studio_idempotency_conflict")
        return record

    def create_voice_profile(
        self,
        *,
        profile_id: str,
        name: str,
        default_voice: str,
        default_speed: float,
        chapter_overrides_json: str | None,
    ) -> VoiceProfileRow:
        now = _utcnow_iso()
        q = (
            "INSERT INTO audiobook_voice_profiles (profile_id, user_id, name, default_voice, default_speed, chapter_overrides_json, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            profile_id,
            self.user_id,
            name,
            default_voice,
            default_speed,
            chapter_overrides_json,
            now,
            now,
        )
        self.backend.execute(q, params)
        return self.get_voice_profile(profile_id)

    def get_voice_profile(self, profile_id: str) -> VoiceProfileRow:
        q = (
            "SELECT profile_id, user_id, name, default_voice, default_speed, chapter_overrides_json, created_at, updated_at "
            "FROM audiobook_voice_profiles WHERE profile_id = ? AND user_id = ?"
        )
        row = self.backend.execute(q, (profile_id, self.user_id)).first
        if not row:
            raise KeyError("voice_profile_not_found")
        return VoiceProfileRow(**row)

    def list_voice_profiles(self, *, limit: int = 100, offset: int = 0) -> list[VoiceProfileRow]:
        q = (
            "SELECT profile_id, user_id, name, default_voice, default_speed, chapter_overrides_json, created_at, updated_at "
            "FROM audiobook_voice_profiles WHERE user_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(q, (self.user_id, limit, offset)).rows
        return [VoiceProfileRow(**row) for row in rows]

    def count_voice_profiles(self) -> int:
        row = self.backend.execute(
            "SELECT COUNT(*) AS total FROM audiobook_voice_profiles WHERE user_id = ?",
            (self.user_id,),
        ).first
        return _count_row_total(row)

    def delete_voice_profile(self, profile_id: str) -> None:
        q = "DELETE FROM audiobook_voice_profiles WHERE profile_id = ? AND user_id = ?"
        res = self.backend.execute(q, (profile_id, self.user_id))
        if res.rowcount <= 0:
            raise KeyError("voice_profile_not_found")

    # ------------------------
    # Reading digest schedules API
    # ------------------------
    @staticmethod
    def _coerce_truthy(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return False
        if isinstance(value, (int, float)):
            return value != 0
        return str(value).strip().lower() in {"1", "true", "yes", "y", "on", "t"}

    def _reading_digest_row_from_db(self, row: dict[str, Any]) -> ReadingDigestScheduleRow:
        return ReadingDigestScheduleRow(
            id=str(row.get("id")),
            tenant_id=str(row.get("tenant_id") or "default"),
            user_id=str(row.get("user_id")),
            name=row.get("name"),
            cron=str(row.get("cron")),
            timezone=row.get("timezone"),
            enabled=self._coerce_truthy(row.get("enabled")),
            require_online=self._coerce_truthy(row.get("require_online")),
            filters_json=row.get("filters_json") or "{}",
            template_id=row.get("template_id"),
            template_name=row.get("template_name"),
            format=str(row.get("format") or "md"),
            retention_days=row.get("retention_days"),
            last_run_at=row.get("last_run_at"),
            next_run_at=row.get("next_run_at"),
            last_status=row.get("last_status"),
            created_at=row.get("created_at"),
            updated_at=row.get("updated_at"),
        )

    def create_reading_digest_schedule(
        self,
        *,
        id: str,
        tenant_id: str,
        name: str | None,
        cron: str,
        timezone: str | None,
        enabled: bool,
        require_online: bool,
        filters: dict[str, Any],
        template_id: int | None,
        template_name: str | None,
        format: str,
        retention_days: int | None,
    ) -> ReadingDigestScheduleRow:
        """Create a reading digest schedule for the current user.

        Params:
            id: Schedule identifier to persist.
            tenant_id: Tenant identifier.
            name: Optional display name.
            cron: Cron expression.
            timezone: Optional IANA timezone.
            enabled: Whether the schedule is active.
            require_online: Whether runs require online status.
            filters: Filter payload stored as JSON.
            template_id: Optional output template id.
            template_name: Optional output template name.
            format: Output format ("md" or "html").
            retention_days: Optional retention window in days.

        Returns:
            Newly created schedule row.

        Raises:
            DatabaseError: Insert or lookup failure.
            KeyError: Schedule not found after insert.
        """
        now = _utcnow_iso()
        enabled_flag = self._coerce_bool_flag(enabled, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        online_flag = self._coerce_bool_flag(require_online, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        params = (
            id,
            tenant_id,
            self.user_id,
            name,
            cron,
            timezone,
            enabled_flag,
            online_flag,
            json.dumps(filters or {}),
            template_id,
            template_name,
            format or "md",
            retention_days,
            None,
            None,
            None,
            now,
            now,
        )
        q = (
            "INSERT INTO reading_digest_schedules ("
            "id, tenant_id, user_id, name, cron, timezone, enabled, require_online, filters_json, "
            "template_id, template_name, format, retention_days, last_run_at, next_run_at, last_status, created_at, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        self._execute_insert(q, params)
        return self.get_reading_digest_schedule(id)

    def update_reading_digest_schedule(self, schedule_id: str, patch: dict[str, Any]) -> ReadingDigestScheduleRow:
        """Update a reading digest schedule for the current user.

        Params:
            schedule_id: Schedule identifier to update.
            patch: Fields to update (filters, schedule fields, or history columns).

        Returns:
            Updated schedule row.

        Raises:
            KeyError: Schedule not found.
            DatabaseError: Update or lookup failure.
        """
        if not patch:
            return self.get_reading_digest_schedule(schedule_id)
        fields = []
        params: list[Any] = []
        if "filters" in patch:
            fields.append("filters_json = ?")
            params.append(json.dumps(patch.get("filters") or {}))
        if "enabled" in patch:
            fields.append("enabled = ?")
            params.append(self._coerce_bool_flag(patch.get("enabled"), postgres=self.backend.backend_type == BackendType.POSTGRESQL))
        if "require_online" in patch:
            fields.append("require_online = ?")
            params.append(self._coerce_bool_flag(patch.get("require_online"), postgres=self.backend.backend_type == BackendType.POSTGRESQL))
        for key in (
            "name",
            "cron",
            "timezone",
            "template_id",
            "template_name",
            "format",
            "retention_days",
            "last_run_at",
            "next_run_at",
            "last_status",
        ):
            if key in patch:
                fields.append(f"{key} = ?")
                params.append(patch.get(key))
        fields.append("updated_at = ?")
        params.append(_utcnow_iso())
        params.extend([schedule_id, self.user_id])
        q = f"UPDATE reading_digest_schedules SET {', '.join(fields)} WHERE id = ? AND user_id = ?"  # nosec B608
        res = self.backend.execute(q, tuple(params))
        if res.rowcount <= 0:
            raise KeyError("reading_digest_schedule_not_found")
        return self.get_reading_digest_schedule(schedule_id)

    def delete_reading_digest_schedule(self, schedule_id: str) -> bool:
        """Delete a reading digest schedule for the current user.

        Params:
            schedule_id: Schedule identifier to delete.

        Returns:
            True when a row was deleted, otherwise False.

        Raises:
            DatabaseError: Delete failure.
        """
        q = "DELETE FROM reading_digest_schedules WHERE id = ? AND user_id = ?"
        res = self.backend.execute(q, (schedule_id, self.user_id))
        return res.rowcount > 0

    def get_reading_digest_schedule(self, schedule_id: str) -> ReadingDigestScheduleRow:
        """Fetch a reading digest schedule for the current user.

        Params:
            schedule_id: Schedule identifier to retrieve.

        Returns:
            Schedule row.

        Raises:
            KeyError: Schedule not found.
            DatabaseError: Query failure.
        """
        schedule = self.find_reading_digest_schedule(schedule_id)
        if schedule is None:
            raise KeyError("reading_digest_schedule_not_found")
        return schedule

    def find_reading_digest_schedule(self, schedule_id: str) -> ReadingDigestScheduleRow | None:
        """Distinguish an absent schedule from a failed owner lookup or query."""
        query = "SELECT * FROM reading_digest_schedules WHERE id = ? AND user_id = ?"
        row = self.backend.execute(query, (schedule_id, self.user_id)).first
        return self._reading_digest_row_from_db(row) if row else None

    def list_reading_digest_owner_ids_page(self, *, after: str | None, limit: int) -> list[str]:
        """Discover only enabled schedule owners in the shared store for the background scheduler."""
        scope = get_scope()
        if self.backend.backend_type != BackendType.POSTGRESQL or scope is None or not scope.is_admin:
            raise PermissionError("reading_digest_owner_discovery_requires_service_scope")
        query = "SELECT DISTINCT user_id FROM reading_digest_schedules WHERE enabled = ?"
        params: list[Any] = [True]
        if after is not None:
            query += " AND user_id > ?"
            params.append(after)
        query += " ORDER BY user_id LIMIT ?"
        rows = self.backend.execute(query, (*params, min(1000, max(1, limit)))).rows
        return [str(row["user_id"]) for row in rows]

    def list_enabled_reading_digest_schedules_page(
        self, *, after: str | None, limit: int
    ) -> list[ReadingDigestScheduleRow]:
        """Page one owner's enabled schedules across tenants by immutable schedule ID."""
        query = "SELECT * FROM reading_digest_schedules WHERE user_id = ? AND enabled = ?"
        enabled = self._coerce_bool_flag(True, postgres=self.backend_type == BackendType.POSTGRESQL)
        params: list[Any] = [self.user_id, enabled]
        if after is not None:
            query += " AND id > ?"
            params.append(after)
        query += " ORDER BY id LIMIT ?"
        rows = self.backend.execute(query, (*params, min(1000, max(1, limit)))).rows
        return [self._reading_digest_row_from_db(row) for row in rows]

    def record_reading_digest_timer_page(self, timers: list[tuple[ReadingDigestScheduleRow, str]]) -> None:
        """Save next fires for the scanned revisions without overwriting a racing edit or due claim."""
        enabled = self._coerce_bool_flag(True, postgres=self.backend_type == BackendType.POSTGRESQL)
        now = _utcnow_iso()
        with self.transaction() as conn:
            self.backend.execute_many(
                "UPDATE reading_digest_schedules SET next_run_at = ?, updated_at = ? "
                "WHERE user_id = ? AND id = ? AND enabled = ? AND updated_at = ? "
                "AND COALESCE(next_run_at, '') = COALESCE(?, '')",
                [
                    (next_run, now, self.user_id, row.id, enabled, row.updated_at, row.next_run_at)
                    for row, next_run in timers
                ],
                connection=conn,
            )

    def list_reading_digest_schedules(
        self,
        *,
        tenant_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[ReadingDigestScheduleRow], int]:
        """List reading digest schedules for the current user and tenant.

        Params:
            tenant_id: Tenant identifier to filter schedules.
            limit: Maximum number of rows to return.
            offset: Starting offset for pagination.

        Returns:
            Tuple of (schedule rows, total count).

        Raises:
            DatabaseError: Query failure.
        """
        where = "user_id = ? AND tenant_id = ?"
        params: list[Any] = [self.user_id, tenant_id]
        count_q = f"SELECT COUNT(*) AS cnt FROM reading_digest_schedules WHERE {where}"  # nosec B608
        total = int(self.backend.execute(count_q, tuple(params)).scalar or 0)
        q = (
            "SELECT * FROM reading_digest_schedules "  # nosec B608
            f"WHERE {where} ORDER BY created_at DESC LIMIT ? OFFSET ?"
        )
        rows = self.backend.execute(q, (*params, limit, offset)).rows
        return [self._reading_digest_row_from_db(row) for row in rows], total

    def find_reading_digest_output(self, job_id: int) -> OutputArtifactRow | None:
        """Find the owner's first active publication, including jobs rendered before output keys."""
        row = self.backend.execute(
            "SELECT id, user_id, job_id, run_id, type, title, format, storage_path, metadata_json, "
            "workspace_tag, created_at, media_item_id, chatbook_path, idempotency_key "
            "FROM outputs WHERE user_id = ? AND job_id = ? AND type = 'reading_digest' AND deleted = 0 "
            "ORDER BY id LIMIT 1",
            (self.user_id, job_id),
        ).first
        return CollectionsDatabase.OutputArtifactRow(**row) if row else None

    def finish_reading_digest_run(self, schedule_id: str, started_at: str, status: str) -> None:
        """Close only the matching running attempt, leaving later schedule claims intact."""
        self.backend.execute(
            "UPDATE reading_digest_schedules SET last_status = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ? AND last_status = 'running' AND last_run_at = ?",
            (status, _utcnow_iso(), schedule_id, self.user_id, started_at),
        )

    def set_reading_digest_history(
        self,
        schedule_id: str,
        *,
        last_run_at: str | None = None,
        next_run_at: str | None = None,
        last_status: str | None = None,
    ) -> None:
        """Update reading digest schedule history fields for the current user.

        Params:
            schedule_id: Schedule identifier to update.
            last_run_at: ISO timestamp of last run (optional).
            next_run_at: ISO timestamp of next scheduled run (optional).
            last_status: Last run status string (optional).

        Returns:
            None.

        Raises:
            KeyError: Schedule not found.
            DatabaseError: Update failure.
        """
        update: dict[str, Any] = {}
        if last_run_at is not None:
            update["last_run_at"] = last_run_at
        if next_run_at is not None:
            update["next_run_at"] = next_run_at
        if last_status is not None:
            update["last_status"] = last_status
        if not update:
            return
        self.update_reading_digest_schedule(schedule_id, update)

    def try_claim_reading_digest_run(
        self,
        schedule_id: str,
        *,
        expected_next_run_at: str | None,
        next_run_at: str | None,
        last_run_at: str | None,
        last_status: str | None,
        disallow_statuses: tuple[str, ...] | None = None,
    ) -> bool:
        """Claim a run only if the schedule is still enabled and its slot matches.

        Params:
            schedule_id: Schedule identifier to claim.
            expected_next_run_at: Required current next_run_at for optimistic claim.
            next_run_at: New next_run_at timestamp to set.
            last_run_at: Last run timestamp to set.
            last_status: Last run status to set.
            disallow_statuses: Status values that block the claim.

        Returns:
            True if the schedule was updated (claim succeeded), otherwise False.

        Raises:
            DatabaseError: Update failure.
        """
        fields = ["next_run_at = ?", "last_run_at = ?", "last_status = ?"]
        enabled = self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        params: list[Any] = [next_run_at, last_run_at, last_status, schedule_id, self.user_id, enabled]
        status_clause = ""
        status_params: list[Any] = []
        if disallow_statuses:
            placeholders = ", ".join(["?"] * len(disallow_statuses))
            status_clause = f" AND (last_status IS NULL OR last_status NOT IN ({placeholders}))"
            status_params.extend(disallow_statuses)
        if expected_next_run_at is None:
            q = (
                f"UPDATE reading_digest_schedules SET {', '.join(fields)} "  # nosec B608
                "WHERE id = ? AND user_id = ? AND enabled = ? AND next_run_at IS NULL"
                f"{status_clause}"
            )
        else:
            q = (
                f"UPDATE reading_digest_schedules SET {', '.join(fields)} "  # nosec B608
                "WHERE id = ? AND user_id = ? AND enabled = ? AND next_run_at = ?"
                f"{status_clause}"
            )
            params.append(expected_next_run_at)
        params.extend(status_params)
        res = self.backend.execute(q, tuple(params))
        return res.rowcount > 0

    # ------------------------
    # Reminder tasks API
    # ------------------------
    @contextlib.contextmanager
    def notification_snooze_snapshot(self) -> Generator[Any, None, None]:
        """Read explicit and historical ownership on one backend and snapshot."""
        with self._operation_backend_pin(), self._read_snapshot() as connection:
            yield connection

    @contextlib.contextmanager
    def reminder_transaction(
        self, *, connection: Any = None, changing_snooze: bool = False
    ) -> Generator[Any, None, None]:
        """Coordinate task changes with snooze ownership, reusing an enclosing reminder transaction."""
        if connection is not None:
            yield connection
            return
        with self.transaction() as connection:
            if self.backend.backend_type == BackendType.POSTGRESQL:
                # Task edits and deliveries may run together. A snooze change needs
                # the entire owner's set of candidates to stay stable during matching.
                query = (
                    "SELECT pg_advisory_xact_lock(hashtextextended(?, 0))"
                    if changing_snooze
                    else "SELECT pg_advisory_xact_lock_shared(hashtextextended(?, 0))"
                )
                self.backend.execute(query, (f"notification-snooze:{self.user_id}",), connection=connection)
            yield connection

    def _reminder_task_row_from_db(self, row: dict[str, Any]) -> ReminderTaskRow:
        return ReminderTaskRow(
            id=str(row.get("id")),
            user_id=str(row.get("user_id")),
            tenant_id=str(row.get("tenant_id") or "default"),
            title=str(row.get("title") or ""),
            body=row.get("body"),
            link_type=row.get("link_type"),
            link_id=row.get("link_id"),
            link_url=row.get("link_url"),
            schedule_kind=str(row.get("schedule_kind") or ""),
            run_at=row.get("run_at"),
            cron=row.get("cron"),
            timezone=row.get("timezone"),
            enabled=self._coerce_bool_setting(row.get("enabled"), True),
            last_run_at=row.get("last_run_at"),
            next_run_at=row.get("next_run_at"),
            last_status=row.get("last_status"),
            created_at=str(row.get("created_at") or ""),
            updated_at=str(row.get("updated_at") or ""),
        )

    def create_reminder_task(
        self,
        *,
        title: str,
        body: str | None,
        schedule_kind: str,
        run_at: str | None,
        cron: str | None,
        timezone: str | None,
        enabled: bool = True,
        link_type: str | None = None,
        link_id: str | None = None,
        link_url: str | None = None,
        tenant_id: str = "default",
        connection: Any = None,
    ) -> str:
        now = _utcnow_iso()
        task_id = uuid4().hex
        enabled_flag = self._coerce_bool_flag(enabled, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        q = (
            "INSERT INTO reminder_tasks ("
            "id, user_id, tenant_id, title, body, link_type, link_id, link_url, "
            "schedule_kind, run_at, cron, timezone, enabled, last_run_at, next_run_at, last_status, created_at, updated_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            task_id,
            self.user_id,
            tenant_id,
            title,
            body,
            link_type,
            link_id,
            link_url,
            schedule_kind,
            run_at,
            cron,
            timezone,
            enabled_flag,
            None,
            None,
            None,
            now,
            now,
        )
        with self.reminder_transaction(connection=connection) as conn:
            self._execute_insert(q, params, connection=conn)
        return task_id

    def get_reminder_task(self, task_id: str, *, connection: Any = None, for_update: bool = False) -> ReminderTaskRow:
        query = "SELECT * FROM reminder_tasks WHERE id = ? AND user_id = ?"
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(query, (task_id, self.user_id), connection=connection).first
        if not row:
            raise KeyError("reminder_task_not_found")
        return self._reminder_task_row_from_db(row)

    def list_reminder_tasks(self, *, include_disabled: bool = True, connection: Any = None) -> list[ReminderTaskRow]:
        params: list[Any] = [self.user_id]
        where = "user_id = ?"
        if not include_disabled:
            where += " AND enabled = ?"
            params.append(self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL))
        q = f"SELECT * FROM reminder_tasks WHERE {where} ORDER BY created_at DESC"  # nosec B608
        rows = self.backend.execute(q, tuple(params), connection=connection).rows
        return [self._reminder_task_row_from_db(row) for row in rows]

    def update_reminder_task(self, task_id: str, patch: dict[str, Any], *, connection: Any = None) -> ReminderTaskRow:
        if not patch:
            return self.get_reminder_task(task_id, connection=connection)
        public_fields = patch.keys() - {"last_run_at", "next_run_at", "last_status"}
        disable_only = public_fields == {"enabled"} and patch["enabled"] is False
        if patch.get("enabled") is False:
            patch = {**patch, "next_run_at": None}
        fields: list[str] = []
        params: list[Any] = []
        for key in (
            "title",
            "body",
            "link_type",
            "link_id",
            "link_url",
            "schedule_kind",
            "run_at",
            "cron",
            "timezone",
            "last_run_at",
            "last_status",
        ):
            if key in patch:
                fields.append(f"{key} = ?")
                params.append(patch.get(key))
        if "next_run_at" in patch:
            # A delayed scheduler write may arrive after another worker disabled the task.
            assignment = "?" if "enabled" in patch else "CASE WHEN enabled THEN ? ELSE NULL END"
            fields.append(f"next_run_at = {assignment}")
            params.append(patch["next_run_at"])
        if "enabled" in patch:
            fields.append("enabled = ?")
            params.append(
                self._coerce_bool_flag(
                    patch.get("enabled"),
                    postgres=self.backend.backend_type == BackendType.POSTGRESQL,
                )
            )
        fields.append("updated_at = ?")
        params.append(_utcnow_iso())
        params.extend([task_id, self.user_id])
        query = f"UPDATE reminder_tasks SET {', '.join(fields)} WHERE id = ? AND user_id = ? RETURNING *"  # nosec B608
        with self.reminder_transaction(connection=connection) as conn:
            # Owners can disable an invalid schedule saved by an older version.
            if public_fields and not disable_only:
                # SQLite begins IMMEDIATE; PostgreSQL locks the owner's row before validating a partial edit.
                current = self.get_reminder_task(task_id, connection=conn, for_update=True)
                build_reminder_trigger(
                    patch.get("schedule_kind", current.schedule_kind), patch.get("run_at", current.run_at),
                    patch.get("cron", current.cron), patch.get("timezone", current.timezone),
                )
            row = self.backend.execute(query, tuple(params), connection=conn).first
            if not row:
                raise KeyError("reminder_task_not_found")
            return self._reminder_task_row_from_db(row)

    def delete_reminder_task(self, task_id: str, *, connection: Any = None) -> bool:
        with self.reminder_transaction(connection=connection) as conn:
            res = self.backend.execute(
                "DELETE FROM reminder_tasks WHERE id = ? AND user_id = ?",
                (task_id, self.user_id),
                connection=conn,
            )
            return bool(res.rowcount and res.rowcount > 0)

    def try_claim_reminder_task_slot(
        self,
        task_id: str,
        *,
        expected_next_run_at: str | None,
        next_run_at: str | None,
        last_run_at: str | None,
        last_status: str | None,
        disallow_statuses: tuple[str, ...] | None = None,
        queued_claim_at: str | None = None,
    ) -> bool:
        """Attempt to claim a reminder slot with optimistic next_run_at matching."""
        fields = ["next_run_at = ?", "last_run_at = ?", "last_status = ?", "updated_at = ?"]
        params: list[Any] = [next_run_at, last_run_at, last_status, _utcnow_iso(), task_id, self.user_id]
        status_clause = ""
        status_params: list[Any] = []
        if disallow_statuses:
            placeholders = ", ".join(["?"] * len(disallow_statuses))
            status_clause = f" AND (last_status IS NULL OR last_status NOT IN ({placeholders}))"
            status_params.extend(disallow_statuses)
        enabled_true = self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        if expected_next_run_at is None:
            q = (
                f"UPDATE reminder_tasks SET {', '.join(fields)} "  # nosec B608
                "WHERE id = ? AND user_id = ? AND enabled = ? AND next_run_at IS NULL"
                f"{status_clause}"
            )
        else:
            q = (
                f"UPDATE reminder_tasks SET {', '.join(fields)} "  # nosec B608
                "WHERE id = ? AND user_id = ? AND enabled = ? AND next_run_at = ?"
                f"{status_clause}"
            )
            params.append(expected_next_run_at)
        params.insert(6, enabled_true)
        params.extend(status_params)
        if queued_claim_at is not None:
            q += " AND last_status = 'queued' AND last_run_at = ?"
            params.append(queued_claim_at)
        res = self.backend.execute(q, tuple(params))
        return res.rowcount > 0

    def _reminder_task_run_row_from_db(self, row: dict[str, Any]) -> ReminderTaskRunRow:
        return ReminderTaskRunRow(
            id=int(row.get("id")),
            task_id=str(row.get("task_id") or ""),
            user_id=str(row.get("user_id") or ""),
            scheduled_for=row.get("scheduled_for"),
            job_id=row.get("job_id"),
            run_slot_utc=str(row.get("run_slot_utc") or ""),
            run_slot_key=str(row.get("run_slot_key") or ""),
            status=str(row.get("status") or ""),
            error=row.get("error"),
            created_at=str(row.get("created_at") or ""),
            started_at=row.get("started_at"),
            completed_at=row.get("completed_at"),
        )

    def create_reminder_task_run(
        self,
        *,
        task_id: str,
        scheduled_for: str | None,
        job_id: str | None,
        run_slot_utc: str,
        run_slot_key: str,
        status: str,
        error: str | None = None,
        started_at: str | None = None,
        completed_at: str | None = None,
        connection: Any = None,
    ) -> ReminderTaskRunRow:
        now = _utcnow_iso()
        q = (
            "INSERT INTO reminder_task_runs ("
            "task_id, user_id, scheduled_for, job_id, run_slot_utc, run_slot_key, status, error, "
            "created_at, started_at, completed_at"
            ") SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? "
            # Deleted tasks deliberately retain skipped runs. A foreign task must
            # never reserve the (task_id, run_slot_key) slot of its real owner.
            "WHERE NOT EXISTS (SELECT 1 FROM reminder_tasks WHERE id = ? AND user_id <> ?) "
            "ON CONFLICT(task_id, run_slot_key) DO NOTHING"
        )
        params = (
            task_id,
            self.user_id,
            scheduled_for,
            job_id,
            run_slot_utc,
            run_slot_key,
            status,
            error,
            now,
            started_at,
            completed_at,
            task_id,
            self.user_id,
        )
        self.backend.execute(q, params, connection=connection)
        return self.get_reminder_task_run_by_slot(task_id=task_id, run_slot_key=run_slot_key, connection=connection)

    def get_reminder_task_run_by_slot(
        self, *, task_id: str, run_slot_key: str, connection: Any = None
    ) -> ReminderTaskRunRow:
        query = "SELECT * FROM reminder_task_runs WHERE task_id = ? AND user_id = ? AND run_slot_key = ?"
        if connection is not None and self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(
            query,
            (task_id, self.user_id, run_slot_key),
            connection=connection,
        ).first
        if not row:
            raise KeyError("reminder_task_run_not_found")
        return self._reminder_task_run_row_from_db(row)

    def update_reminder_task_run_status(
        self,
        *,
        run_id: int,
        status: str,
        error: str | None = None,
        completed_at: str | None = None,
        connection: Any = None,
    ) -> ReminderTaskRunRow:
        q = (
            "UPDATE reminder_task_runs SET status = ?, error = ?, completed_at = ? "
            "WHERE id = ? AND user_id = ?"
        )
        res = self.backend.execute(q, (status, error, completed_at, run_id, self.user_id), connection=connection)
        if res.rowcount <= 0:
            raise KeyError("reminder_task_run_not_found")
        row = self.backend.execute(
            "SELECT * FROM reminder_task_runs WHERE id = ? AND user_id = ?",
            (run_id, self.user_id), connection=connection,
        ).first
        if not row:
            raise KeyError("reminder_task_run_not_found")
        return self._reminder_task_run_row_from_db(row)

    def finish_reminder_task_slot(
        self, task_id: str, *, status: str, completed_at: str, disable: bool, connection: Any,
    ) -> None:
        """Update parent bookkeeping while the caller holds its delivery transaction lock."""
        query = "UPDATE reminder_tasks SET last_run_at = ?, last_status = ?, updated_at = ?"
        if disable:
            query += ", enabled = FALSE, next_run_at = NULL"
        self.backend.execute(
            query + " WHERE id = ? AND user_id = ?", (completed_at, status, completed_at, task_id, self.user_id),
            connection=connection,
        )

    # ------------------------
    # Notifications API
    # ------------------------
    def _notification_row_from_db(self, row: dict[str, Any]) -> UserNotificationRow:
        return UserNotificationRow(
            id=int(row.get("id")),
            user_id=str(row.get("user_id")),
            kind=str(row.get("kind") or ""),
            title=str(row.get("title") or ""),
            message=str(row.get("message") or ""),
            severity=str(row.get("severity") or "info"),
            source_task_id=row.get("source_task_id"),
            source_task_run_id=(int(row["source_task_run_id"]) if row.get("source_task_run_id") is not None else None),
            source_job_id=row.get("source_job_id"),
            source_domain=row.get("source_domain"),
            source_job_type=row.get("source_job_type"),
            link_type=row.get("link_type"),
            link_id=row.get("link_id"),
            link_url=row.get("link_url"),
            dedupe_key=row.get("dedupe_key"),
            retention_until=row.get("retention_until"),
            archived_at=row.get("archived_at"),
            created_at=str(row.get("created_at") or ""),
            read_at=row.get("read_at"),
            dismissed_at=row.get("dismissed_at"),
            snooze_task_id=row.get("snooze_task_id"),
            delivery_status=str(row.get("delivery_status") or "pending"),
            delivered_at=row.get("delivered_at"),
        )

    def get_notification_by_dedupe_key(
        self, dedupe_key: str, *, connection: Any = None,
    ) -> UserNotificationRow | None:
        """Read the receipt for an inbox publication on the current owner's connection."""
        row = self.backend.execute(
            "SELECT * FROM user_notifications WHERE user_id = ? AND dedupe_key = ?",
            (self.user_id, dedupe_key), connection=connection,
        ).first
        return self._notification_row_from_db(row) if row else None

    def create_user_notification(
        self,
        *,
        kind: str,
        title: str,
        message: str,
        severity: str,
        source_task_id: str | None = None,
        source_task_run_id: int | None = None,
        source_job_id: str | None = None,
        source_domain: str | None = None,
        source_job_type: str | None = None,
        link_type: str | None = None,
        link_id: str | None = None,
        link_url: str | None = None,
        dedupe_key: str | None = None,
        retention_until: str | None = None,
        connection: Any = None,
    ) -> UserNotificationRow:
        now = _utcnow_iso()
        q = (
            "INSERT INTO user_notifications ("
            "user_id, kind, title, message, severity, source_task_id, source_task_run_id, source_job_id, "
            "source_domain, source_job_type, link_type, link_id, link_url, dedupe_key, retention_until, archived_at, "
            "created_at, read_at, dismissed_at, delivery_status, delivered_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        )
        params = (
            self.user_id,
            kind,
            title,
            message,
            severity,
            source_task_id,
            source_task_run_id,
            source_job_id,
            source_domain,
            source_job_type,
            link_type,
            link_id,
            link_url,
            dedupe_key,
            retention_until,
            None,
            now,
            None,
            None,
            "pending",
            None,
        )
        if dedupe_key:
            q += " ON CONFLICT(user_id, dedupe_key) WHERE dedupe_key IS NOT NULL DO NOTHING"
        row = self.backend.execute(q + " RETURNING *", params, connection=connection).first
        if row:
            return self._notification_row_from_db(row)
        if dedupe_key:
            existing = self.get_notification_by_dedupe_key(dedupe_key, connection=connection)
            if existing:
                return existing
        raise DatabaseError("Failed to create user notification")

    def update_notification_delivery_status(
        self,
        notification_id: int,
        status: str,
        delivered_at: str | None = None,
    ) -> bool:
        """Update the delivery_status (and optionally delivered_at) of a notification."""
        if delivered_at is not None:
            cursor = self.backend.execute(
                "UPDATE user_notifications SET delivery_status = ?, delivered_at = ? WHERE id = ? AND user_id = ?",
                (status, delivered_at, notification_id, self.user_id),
            )
        else:
            cursor = self.backend.execute(
                "UPDATE user_notifications SET delivery_status = ?, delivered_at = NULL WHERE id = ? AND user_id = ?",
                (status, notification_id, self.user_id),
            )
        return bool(cursor.rowcount and cursor.rowcount > 0)

    def list_user_notifications(
        self,
        *,
        include_archived: bool = False,
        limit: int = 100,
        offset: int = 0,
        kind: str | None = None,
    ) -> list[UserNotificationRow]:
        params: list[Any] = [self.user_id]
        where = "user_id = ?"
        if not include_archived:
            where += " AND archived_at IS NULL AND dismissed_at IS NULL"
        if kind is not None:
            where += " AND kind = ?"
            params.append(kind)
        q = f"SELECT * FROM user_notifications WHERE {where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?"  # nosec B608
        params.extend([limit, offset])
        rows = self.backend.execute(q, tuple(params)).rows
        return [self._notification_row_from_db(row) for row in rows]

    def count_user_notifications(self, *, include_archived: bool = False, kind: str | None = None) -> int:
        params: list[Any] = [self.user_id]
        where = "user_id = ?"
        if not include_archived:
            where += " AND archived_at IS NULL AND dismissed_at IS NULL"
        if kind is not None:
            where += " AND kind = ?"
            params.append(kind)
        row = self.backend.execute(
            f"SELECT COUNT(*) AS total FROM user_notifications WHERE {where}",  # nosec B608
            tuple(params),
        ).first
        if row is None:
            return 0
        return _count_row_total(row)

    def list_user_dismissed_notifications(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[UserNotificationRow]:
        rows = self.backend.execute(
            (
                "SELECT * FROM user_notifications "
                "WHERE user_id = ? AND dismissed_at IS NOT NULL "
                "ORDER BY created_at DESC LIMIT ? OFFSET ?"
            ),
            (self.user_id, limit, offset),
        ).rows
        return [self._notification_row_from_db(row) for row in rows]

    def list_user_notifications_by_snooze_task_ids(
        self,
        task_ids: Iterable[str],
        *,
        include_undismissed: bool = False,
        connection: Any = None,
    ) -> list[UserNotificationRow]:
        """Return linked notifications, including incomplete snoozes when requested."""
        normalized_ids = sorted({str(task_id).strip() for task_id in task_ids if str(task_id).strip()})
        if not normalized_ids:
            return []

        all_rows: list[dict[str, Any]] = []
        chunk_size = 500
        for start in range(0, len(normalized_ids), chunk_size):
            chunk = normalized_ids[start : start + chunk_size]
            placeholders = ",".join(["?"] * len(chunk))
            rows = self.backend.execute(
                (
                    "SELECT * FROM user_notifications "
                    f"WHERE user_id = ? AND (? OR dismissed_at IS NOT NULL) AND snooze_task_id IN ({placeholders}) "  # nosec B608
                    "ORDER BY created_at DESC"
                ),
                (self.user_id, include_undismissed, *chunk),
                connection=connection,
            ).rows
            all_rows.extend(rows)

        all_rows.sort(key=lambda row: (str(row.get("created_at") or ""), int(row.get("id") or 0)), reverse=True)
        return [self._notification_row_from_db(row) for row in all_rows]

    def count_notification_snoozes(self, *, title_prefix: str, connection: Any) -> tuple[int, bool]:
        """Count active dismissed links and flag possible historical tasks in one read."""
        enabled_flag = self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        row = self.backend.execute(
            """
            SELECT COUNT(CASE WHEN n.dismissed_at <> '' THEN 1 END) AS total,
                   COUNT(CASE WHEN n.id IS NULL AND substr(t.title, 1, ?) = ? THEN 1 END) AS legacy
            """
            + _ACTIVE_SNOOZE_OWNERS,
            (len(title_prefix), title_prefix, self.user_id, enabled_flag),
            connection=connection,
        ).first
        if row is None:
            raise DatabaseError("Missing notification snooze count")
        return int(row["total"]), bool(row["legacy"])

    def list_linked_notification_snoozes(
        self,
        *,
        limit: int,
        offset: int = 0,
        notification_ids: list[int] | None = None,
        connection: Any,
    ) -> list[tuple[UserNotificationRow, str]]:
        """Read the requested linked page or annotate only the supplied archive IDs."""
        enabled_flag = self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        query = "SELECT n.*, t.run_at AS snooze_until " + _ACTIVE_SNOOZE_OWNERS + " AND n.dismissed_at <> ''"
        params: list[Any] = [self.user_id, enabled_flag]
        if notification_ids is not None:
            if not notification_ids:
                return []
            query += " AND n.id IN (" + ", ".join("?" for _ in notification_ids) + ")"
            params.extend(notification_ids)
        query += " ORDER BY n.created_at DESC, n.id DESC LIMIT ? OFFSET ?"
        params.extend((limit, offset))
        rows = self.backend.execute(query, tuple(params), connection=connection).rows
        return [(self._notification_row_from_db(row), row["snooze_until"]) for row in rows]

    def list_unlinked_snooze_tasks(self, *, title_prefix: str, connection: Any) -> list[ReminderTaskRow]:
        """Reserve all explicit owners before considering a task for historical matching."""
        enabled_flag = self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        rows = self.backend.execute(
            "SELECT t.* " + _ACTIVE_SNOOZE_OWNERS + _UNLINKED_SNOOZE,
            (self.user_id, enabled_flag, len(title_prefix), title_prefix),
            connection=connection,
        ).rows
        return [self._reminder_task_row_from_db(row) for row in rows]

    def list_user_notification_snooze_task_ids(
        self, *, include_undismissed: bool = False, connection: Any = None
    ) -> list[str]:
        """Return explicit task links, optionally including historical incomplete snoozes."""
        rows = self.backend.execute(
            (
                "SELECT DISTINCT snooze_task_id FROM user_notifications "
                "WHERE user_id = ? AND (? OR dismissed_at IS NOT NULL) "
                "AND snooze_task_id IS NOT NULL AND snooze_task_id != '' "
                "ORDER BY snooze_task_id"
            ),
            (self.user_id, include_undismissed),
            connection=connection,
        ).rows
        return [str(row.get("snooze_task_id") or "") for row in rows if row.get("snooze_task_id")]

    def list_user_legacy_snooze_candidate_notifications(
        self,
        *,
        title_prefix: str | None = None,
        limit: int = 100,
        offset: int = 0,
        connection: Any = None,
    ) -> list[UserNotificationRow]:
        """Optionally restrict the historical scan to signatures of unowned active tasks."""
        prefix_length = len(title_prefix or "")
        enabled_flag = self._coerce_bool_flag(True, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        rows = self.backend.execute(
            """
            SELECT * FROM user_notifications
            WHERE user_id = ? AND dismissed_at IS NOT NULL AND snooze_task_id IS NULL
              AND (? OR (title, message, COALESCE(link_type, ''), COALESCE(link_id, ''), COALESCE(link_url, '')) IN (
                  SELECT substr(t.title, ?), COALESCE(t.body, ''), COALESCE(t.link_type, ''),
                         COALESCE(t.link_id, ''), COALESCE(t.link_url, '')
                  FROM reminder_tasks AS t
                  WHERE t.user_id = ? AND t.enabled = ? AND t.schedule_kind = 'one_time' AND t.run_at <> ''
                    AND substr(t.title, 1, ?) = ?
                    AND NOT EXISTS (
                        SELECT 1 FROM user_notifications AS owner
                        WHERE owner.user_id = t.user_id AND owner.snooze_task_id = t.id
                    )
              ))
            ORDER BY dismissed_at, id LIMIT ? OFFSET ?
            """,
            (
                self.user_id,
                title_prefix is None,
                prefix_length + 1,
                self.user_id,
                enabled_flag,
                prefix_length,
                title_prefix,
                limit,
                offset,
            ),
            connection=connection,
        ).rows
        return [self._notification_row_from_db(row) for row in rows]

    def list_user_notifications_after_id(
        self,
        *,
        after_id: int,
        limit: int = 100,
        include_archived: bool = False,
    ) -> list[UserNotificationRow]:
        bounded_limit = max(1, min(1000, int(limit)))
        if include_archived:
            q = (
                "SELECT * FROM user_notifications "
                "WHERE user_id = ? AND id > ? "
                "ORDER BY id ASC LIMIT ?"
            )
            params = (self.user_id, int(after_id), bounded_limit)
        else:
            q = (
                "SELECT * FROM user_notifications "
                "WHERE user_id = ? AND archived_at IS NULL AND dismissed_at IS NULL AND id > ? "
                "ORDER BY id ASC LIMIT ?"
            )
            params = (self.user_id, int(after_id), bounded_limit)
        rows = self.backend.execute(q, params).rows
        return [self._notification_row_from_db(row) for row in rows]

    def get_user_notifications_latest_id(self, *, include_archived: bool = False) -> int:
        if include_archived:
            q = "SELECT MAX(id) AS max_id FROM user_notifications WHERE user_id = ?"
            row = self.backend.execute(q, (self.user_id,)).first
        else:
            q = (
                "SELECT MAX(id) AS max_id FROM user_notifications "
                "WHERE user_id = ? AND archived_at IS NULL AND dismissed_at IS NULL"
            )
            row = self.backend.execute(q, (self.user_id,)).first
        if not row:
            return 0
        max_id = row.get("max_id")
        return int(max_id or 0)

    def get_user_notifications_window_floor_id(
        self,
        *,
        window_size: int,
        include_archived: bool = False,
    ) -> int | None:
        bounded_window = max(1, int(window_size))
        offset = bounded_window - 1
        if include_archived:
            q = (
                "SELECT id FROM user_notifications "
                "WHERE user_id = ? "
                "ORDER BY id DESC LIMIT 1 OFFSET ?"
            )
            row = self.backend.execute(q, (self.user_id, offset)).first
        else:
            q = (
                "SELECT id FROM user_notifications "
                "WHERE user_id = ? AND archived_at IS NULL AND dismissed_at IS NULL "
                "ORDER BY id DESC LIMIT 1 OFFSET ?"
            )
            row = self.backend.execute(q, (self.user_id, offset)).first
        if not row:
            return None
        raw_id = row.get("id")
        if raw_id is None:
            return None
        return int(raw_id)

    def get_user_notification(self, notification_id: int, *, connection: Any = None, for_update: bool = False) -> UserNotificationRow:
        query = "SELECT * FROM user_notifications WHERE id = ? AND user_id = ?"
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        row = self.backend.execute(
            query,
            (notification_id, self.user_id),
            connection=connection,
        ).first
        if not row:
            raise KeyError("user_notification_not_found")
        return self._notification_row_from_db(row)

    def list_user_notifications_of_kind(self, kind: str, ids: list[int]) -> list[UserNotificationRow]:
        """The caller's notifications of ``kind`` among ``ids`` (one query, any list size)."""
        if not ids:
            return []
        placeholders = ",".join(["?"] * len(ids))
        rows = self.backend.execute(
            f"SELECT * FROM user_notifications WHERE user_id = ? AND kind = ? AND id IN ({placeholders})",  # nosec B608
            (self.user_id, kind, *ids),
        ).rows
        return [self._notification_row_from_db(row) for row in rows]

    def mark_user_notifications_read(self, ids: list[int]) -> int:
        if not ids:
            return 0
        placeholders = ",".join(["?"] * len(ids))
        q = (
            f"UPDATE user_notifications SET read_at = ? WHERE user_id = ? AND id IN ({placeholders}) "  # nosec B608
            "AND read_at IS NULL"
        )
        params: list[Any] = [_utcnow_iso(), self.user_id, *ids]
        res = self.backend.execute(q, tuple(params))
        return int(res.rowcount or 0)

    def dismiss_user_notification(self, notification_id: int) -> bool:
        q = (
            "UPDATE user_notifications SET dismissed_at = ? "
            "WHERE id = ? AND user_id = ? AND dismissed_at IS NULL"
        )
        res = self.backend.execute(q, (_utcnow_iso(), notification_id, self.user_id))
        return bool(res.rowcount and res.rowcount > 0)

    def set_user_notification_snooze_task(
        self, notification_id: int, task_id: str | None, *, dismiss: bool = False, connection: Any = None
    ) -> bool:
        if dismiss:
            query = (
                "UPDATE user_notifications SET snooze_task_id = ?, "
                "dismissed_at = COALESCE(dismissed_at, ?) WHERE id = ? AND user_id = ?"
            )
            params = (task_id, _utcnow_iso(), notification_id, self.user_id)
        else:
            query = "UPDATE user_notifications SET snooze_task_id = ? WHERE id = ? AND user_id = ?"
            params = (task_id, notification_id, self.user_id)
        result = self.backend.execute(query, params, connection=connection)
        return result.rowcount > 0

    def delete_user_notifications_by_link(
        self,
        *,
        link_type: str,
        link_ids: list[str],
    ) -> int:
        """Hard-delete notifications matching one link type and a bounded list of link ids."""
        if not link_ids:
            return 0
        placeholders = ",".join(["?"] * len(link_ids))
        q = (
            f"DELETE FROM user_notifications WHERE user_id = ? AND link_type = ? AND link_id IN ({placeholders})"  # nosec B608
        )
        params: list[Any] = [self.user_id, str(link_type), *[str(link_id) for link_id in link_ids]]
        res = self.backend.execute(q, tuple(params))
        return int(res.rowcount or 0)

    def count_unread_user_notifications(self) -> int:
        q = (
            "SELECT COUNT(*) AS cnt FROM user_notifications "
            "WHERE user_id = ? AND read_at IS NULL AND dismissed_at IS NULL AND archived_at IS NULL"
        )
        return int(self.backend.execute(q, (self.user_id,)).scalar or 0)

    @staticmethod
    def _parse_iso_utc(value: Any) -> datetime | None:
        if value in (None, ""):
            return None
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError):
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def prune_user_notifications(
        self,
        *,
        now_iso: str | None = None,
        retention_days_by_kind: dict[str, int] | None = None,
        read_dismissed_grace_days: int = 30,
        archive_grace_days: int = 7,
    ) -> tuple[int, int]:
        """Archive expired notifications and hard-delete stale archived notifications.

        Returns:
            (archived_count, deleted_count)
        """
        now_dt = self._parse_iso_utc(now_iso) or datetime.now(timezone.utc)
        now_effective_iso = now_dt.isoformat()

        retention = dict(retention_days_by_kind or {})
        accel_days = max(0, int(read_dismissed_grace_days))
        grace_days = max(0, int(archive_grace_days))
        archived_cutoff_dt = now_dt - timedelta(days=grace_days)

        rows = self.backend.execute(
            "SELECT id, kind, created_at, read_at, dismissed_at, retention_until, archived_at "
            "FROM user_notifications WHERE user_id = ?",
            (self.user_id,),
        ).rows

        archive_ids: list[int] = []
        delete_ids: list[int] = []
        for row in rows:
            if isinstance(row, dict):
                row_id = int(row.get("id"))
                kind = str(row.get("kind") or "")
                created_at = self._parse_iso_utc(row.get("created_at"))
                read_at = self._parse_iso_utc(row.get("read_at"))
                dismissed_at = self._parse_iso_utc(row.get("dismissed_at"))
                retention_until = self._parse_iso_utc(row.get("retention_until"))
                archived_at = self._parse_iso_utc(row.get("archived_at"))
            else:
                row_id = int(row[0])
                kind = str(row[1] or "")
                created_at = self._parse_iso_utc(row[2])
                read_at = self._parse_iso_utc(row[3])
                dismissed_at = self._parse_iso_utc(row[4])
                retention_until = self._parse_iso_utc(row[5])
                archived_at = self._parse_iso_utc(row[6])

            if archived_at is not None:
                if archived_at <= archived_cutoff_dt:
                    delete_ids.append(row_id)
                continue

            expire_candidates: list[datetime] = []
            if retention_until is not None:
                expire_candidates.append(retention_until)

            default_days = retention.get(kind)
            if default_days is not None and default_days > 0 and created_at is not None:
                expire_candidates.append(created_at + timedelta(days=int(default_days)))

            if accel_days > 0:
                if read_at is not None:
                    expire_candidates.append(read_at + timedelta(days=accel_days))
                if dismissed_at is not None:
                    expire_candidates.append(dismissed_at + timedelta(days=accel_days))

            if expire_candidates and min(expire_candidates) <= now_dt:
                archive_ids.append(row_id)

        archived = 0
        if archive_ids:
            placeholders = ",".join(["?"] * len(archive_ids))
            q = (
                f"UPDATE user_notifications SET archived_at = ? "  # nosec B608
                f"WHERE user_id = ? AND archived_at IS NULL AND id IN ({placeholders})"
            )
            params: list[Any] = [now_effective_iso, self.user_id, *archive_ids]
            res = self.backend.execute(q, tuple(params))
            archived = int(res.rowcount or 0)

        deleted = 0
        if delete_ids:
            placeholders = ",".join(["?"] * len(delete_ids))
            q = f"DELETE FROM user_notifications WHERE user_id = ? AND id IN ({placeholders})"  # nosec B608
            delete_params = (self.user_id, *delete_ids)
            res = self.backend.execute(q, delete_params)
            deleted = int(res.rowcount or 0)

        return archived, deleted

    def _notification_preferences_row_from_db(self, row: dict[str, Any]) -> NotificationPreferencesRow:
        return NotificationPreferencesRow(
            user_id=str(row.get("user_id")),
            reminder_enabled=self._coerce_bool_setting(row.get("reminder_enabled"), True),
            job_completed_enabled=self._coerce_bool_setting(row.get("job_completed_enabled"), True),
            job_failed_enabled=self._coerce_bool_setting(row.get("job_failed_enabled"), True),
            updated_at=str(row.get("updated_at") or ""),
        )

    def get_notification_preferences(self, *, connection: Any = None) -> NotificationPreferencesRow:
        row = self.backend.execute(
            "SELECT * FROM notification_preferences WHERE user_id = ?",
            (self.user_id,), connection=connection,
        ).first
        if row:
            return self._notification_preferences_row_from_db(row)
        now = _utcnow_iso()
        return NotificationPreferencesRow(
            user_id=self.user_id,
            reminder_enabled=True,
            job_completed_enabled=True,
            job_failed_enabled=True,
            updated_at=now,
        )

    def update_notification_preferences(
        self,
        *,
        reminder_enabled: bool | None = None,
        job_completed_enabled: bool | None = None,
        job_failed_enabled: bool | None = None,
    ) -> NotificationPreferencesRow:
        current = self.get_notification_preferences()
        reminder = current.reminder_enabled if reminder_enabled is None else bool(reminder_enabled)
        completed = current.job_completed_enabled if job_completed_enabled is None else bool(job_completed_enabled)
        failed = current.job_failed_enabled if job_failed_enabled is None else bool(job_failed_enabled)
        now = _utcnow_iso()

        reminder_flag = self._coerce_bool_flag(reminder, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        completed_flag = self._coerce_bool_flag(completed, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        failed_flag = self._coerce_bool_flag(failed, postgres=self.backend.backend_type == BackendType.POSTGRESQL)
        q = (
            "INSERT INTO notification_preferences (user_id, reminder_enabled, job_completed_enabled, job_failed_enabled, updated_at) "
            "VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(user_id) DO UPDATE SET "
            "reminder_enabled = excluded.reminder_enabled, "
            "job_completed_enabled = excluded.job_completed_enabled, "
            "job_failed_enabled = excluded.job_failed_enabled, "
            "updated_at = excluded.updated_at"
        )
        self.backend.execute(q, (self.user_id, reminder_flag, completed_flag, failed_flag, now))
        return self.get_notification_preferences()

    def _notification_bridge_state_row_from_db(self, row: dict[str, Any]) -> NotificationBridgeStateRow:
        return NotificationBridgeStateRow(
            consumer_name=str(row.get("consumer_name") or ""),
            last_event_id=int(row.get("last_event_id") or 0),
            lease_owner_id=row.get("lease_owner_id"),
            lease_expires_at=row.get("lease_expires_at"),
            updated_at=str(row.get("updated_at") or ""),
        )

    def get_notification_bridge_state(self, *, consumer_name: str) -> NotificationBridgeStateRow:
        row = self.backend.execute(
            "SELECT * FROM notification_bridge_state WHERE consumer_name = ?",
            (consumer_name,),
        ).first
        if row:
            return self._notification_bridge_state_row_from_db(row)
        return NotificationBridgeStateRow(
            consumer_name=consumer_name,
            last_event_id=0,
            lease_owner_id=None,
            lease_expires_at=None,
            updated_at=_utcnow_iso(),
        )

    def try_claim_notification_bridge_lease(
        self,
        *,
        consumer_name: str,
        lease_owner_id: str,
        lease_seconds: int,
        previous_lease_owner_id: str | None = None,
    ) -> NotificationBridgeStateRow | None:
        """Claim an available lease or replace this instance's previous poll token."""
        return self._write_notification_bridge_lease(
            consumer_name,
            lease_owner_id,
            lease_seconds,
            None,
            previous_lease_owner_id,
        )

    def update_notification_bridge_state(
        self,
        *,
        consumer_name: str,
        lease_owner_id: str,
        lease_seconds: int,
        last_event_id: int,
    ) -> NotificationBridgeStateRow | None:
        """Checkpoint and renew only a still-live lease without moving its cursor backwards."""
        return self._write_notification_bridge_lease(consumer_name, lease_owner_id, lease_seconds, last_event_id)

    def _write_notification_bridge_lease(
        self,
        consumer: str,
        owner: str,
        seconds: int,
        cursor: int | None,
        previous_owner: str | None = None,
    ) -> NotificationBridgeStateRow | None:
        if not owner or seconds <= 0:
            raise ValueError("A notification lease needs an owner and a positive duration")
        with self.transaction() as conn:
            if cursor is None:
                self.backend.execute(
                    "INSERT INTO notification_bridge_state (consumer_name, last_event_id, updated_at) "
                    "VALUES (?, 0, ?) ON CONFLICT(consumer_name) DO NOTHING",
                    (consumer, _utcnow_iso()),
                    connection=conn,
                )
            if self.backend.backend_type == BackendType.POSTGRESQL:
                # Wait for conflicting writers before the clock is sampled. SQLite's
                # BEGIN IMMEDIATE already owns the write reservation at this point.
                self.backend.execute(
                    "SELECT consumer_name FROM notification_bridge_state WHERE consumer_name = ? FOR UPDATE",
                    (consumer,),
                    connection=conn,
                )
                live = "CAST(lease_expires_at AS TIMESTAMPTZ) > clock_timestamp()"
                expires = """to_char((clock_timestamp() + ? * interval '1 second') AT TIME ZONE 'UTC',
                                      'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')"""
            else:
                live = "julianday(lease_expires_at) > julianday('now')"
                expires = "strftime('%Y-%m-%dT%H:%M:%f000+00:00', 'now', ? || ' seconds')"
            if cursor is None:
                guard = f"(lease_owner_id IS NULL OR lease_owner_id = ? OR lease_expires_at IS NULL OR NOT ({live}))"
                guard_args: tuple[str | int | None, ...] = (previous_owner,)
            else:
                guard = f"lease_owner_id = ? AND {live} AND COALESCE(last_event_id, 0) <= ?"
                guard_args = (owner, cursor)
            # Only the two fixed backend clock expressions and the operation's guard vary.
            row = self.backend.execute(
                f"UPDATE notification_bridge_state SET last_event_id = COALESCE(?, last_event_id), "  # nosec B608
                f"lease_owner_id = ?, lease_expires_at = {expires}, updated_at = ? "
                f"WHERE consumer_name = ? AND {guard} RETURNING *",
                (cursor, owner, seconds, _utcnow_iso(), consumer, *guard_args),
                connection=conn,
            ).first
        return self._notification_bridge_state_row_from_db(row) if row else None

    def release_notification_bridge_lease(self, *, consumer_name: str, lease_owner_id: str) -> bool:
        q = (
            "UPDATE notification_bridge_state "
            "SET lease_owner_id = NULL, lease_expires_at = NULL, updated_at = ? "
            "WHERE consumer_name = ? AND lease_owner_id = ?"
        )
        res = self.backend.execute(q, (_utcnow_iso(), consumer_name, lease_owner_id))
        return bool(res.rowcount and res.rowcount > 0)

    def _due_output_batches(
        self, backend: DatabaseBackend, now_iso: str, grace_days: int | None, *, connection: Any = None,
    ) -> Generator[list[dict[str, Any]], None, None]:
        """Read possible deadlines in bounded owner/ID order, validating each with one ISO parser."""
        cutoff = _output_instant(now_iso)
        if cutoff is None:
            raise ValueError("Invalid output purge time")
        column = "retention_until" if grace_days is None else "deleted_at"
        scope = "user_id = ?" if grace_days is None else "user_id = ? AND deleted = TRUE"
        try:
            cutoff -= timedelta(days=grace_days or 0)
        except OverflowError:
            if grace_days and grace_days > 0:
                return
            cutoff = datetime.max.replace(tzinfo=timezone.utc)

        # An ISO UTC offset is less than a day. For a YYYY-MM-DD prefix, a later local
        # day cannot be due. Other ISO layouts (including week/basic dates) need the
        # parser. The binary collation keeps the date-prefix comparison locale independent.
        last_local_day = date.fromordinal(min(cutoff.toordinal() + 1, date.max.toordinal())).isoformat()
        collation = '"C"' if backend.backend_type == BackendType.POSTGRESQL else "BINARY"
        query = (
            f"SELECT id, storage_path, type, deleted, {column} AS deadline FROM outputs WHERE {scope} "  # nosec B608 - internal columns
            f"AND {column} IS NOT NULL AND (substr({column}, 5, 1) <> '-' OR substr({column}, 8, 1) <> '-' "
            f"OR substr({column}, 1, 10) COLLATE {collation} <= ?)"
        )
        page_size = self.OUTPUT_PURGE_PAGE_SIZE
        after_id = None
        while True:
            params: tuple = (self.user_id, last_local_day)
            page_query = query
            if after_id is not None:
                page_query += " AND id > ?"
                params += (after_id,)
            rows = backend.execute(page_query + " ORDER BY id LIMIT ?", (*params, page_size), connection=connection).rows
            due = [row for row in rows if (instant := _output_instant(row["deadline"])) is not None and instant <= cutoff]
            if due:
                yield due
            if len(rows) < page_size:
                return
            after_id = rows[-1]["id"]

    def iter_due_output_paths(
        self, *, now_iso: str, soft_deleted_grace_days: int | None = None,
    ) -> Generator[tuple[int, str], None, None]:
        """Stream expired retention or aged deletions in ascending owner-local ID order."""
        for batch in self._due_output_batches(self.backend, now_iso, soft_deleted_grace_days):
            for row in batch:
                yield int(row["id"]), row["storage_path"]

    def list_due_output_paths(self, *, now_iso: str, soft_deleted_grace_days: int | None = None) -> dict[int, str]:
        """Materialize due paths for callers requiring a mapping."""
        return dict(self.iter_due_output_paths(now_iso=now_iso, soft_deleted_grace_days=soft_deleted_grace_days))

    def _delete_due_outputs(self, backend: DatabaseBackend, now: str, grace_days: int | None) -> int:
        """Delete each page only while the selected owner, status and original deadline still apply."""
        scope = "user_id = ?" if grace_days is None else "user_id = ? AND deleted = TRUE"
        column = "retention_until" if grace_days is None else "deleted_at"
        removed = 0
        with backend.transaction() as conn:
            usage_locked = False
            for batch in self._due_output_batches(backend, now, grace_days, connection=conn):
                if not usage_locked and any(not row["deleted"] and _is_audiobook_output_type(row["type"]) for row in batch):
                    self.lock_audiobook_usage(conn)
                    usage_locked = True
                pairs = ", ".join(["(?, ?)"] * len(batch))
                params = [self.user_id]
                for row in batch:
                    params.extend((row["id"], row["deadline"]))
                result = backend.execute(
                    f"DELETE FROM outputs WHERE {scope} AND (id, {column}) IN (VALUES {pairs}) RETURNING type, deleted, metadata_json, storage_path",  # nosec B608
                    params,
                    connection=conn,
                )
                removed += len(result.rows)
                released = 0
                for row in result.rows:
                    if not row["deleted"] and _is_audiobook_output_type(row["type"]):
                        size = _extract_output_byte_size(row["metadata_json"])
                        if size is None:
                            size = _resolve_output_size_bytes(self.user_id, row["storage_path"])
                        released += size or 0
                if released:
                    self.update_audiobook_output_usage(-released, connection=conn)
        return removed

    def purge_expired_outputs(self) -> int:
        """Hard delete expired/retained outputs. Returns number of rows removed."""
        now = _utcnow_iso()
        backend = self.backend
        removed = self._delete_due_outputs(backend, now, None)
        try:
            return removed + self._delete_due_outputs(backend, now, 30)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS:
            return removed

    # ------------------------
    # File artifacts API
    # ------------------------
    @dataclass
    class FileArtifactRow:
        id: int
        user_id: str
        file_type: str
        title: str
        structured_json: str
        validation_json: str
        export_status: str
        export_format: str | None
        export_storage_path: str | None
        export_bytes: int | None
        export_content_type: str | None
        export_job_id: str | None
        export_expires_at: str | None
        export_consumed_at: str | None
        metadata_json: str | None
        created_at: str
        updated_at: str
        retention_until: str | None = None
        export_generation: str = ""

        @property
        def export_ref(self) -> FileExportRef:
            return FileExportRef(self.id, self.export_storage_path, self.export_generation, self.export_expires_at)

    def create_file_artifact(
        self,
        *,
        file_type: str,
        title: str,
        structured_json: str,
        validation_json: str,
        export_status: str = "none",
        export_format: str | None = None,
        export_storage_path: str | None = None,
        export_bytes: int | None = None,
        export_content_type: str | None = None,
        export_job_id: str | None = None,
        export_expires_at: str | None = None,
        export_consumed_at: str | None = None,
        metadata_json: str | None = None,
        retention_until: str | None = None,
        connection: Any | None = None,
    ) -> CollectionsDatabase.FileArtifactRow:
        """Create a file artifact record and return the stored row."""
        now = _utcnow_iso()
        resolved_storage_path = None
        if export_storage_path is not None:
            resolved_storage_path = self.resolve_temp_output_storage_path(export_storage_path)
        q = (
            "INSERT INTO file_artifacts (user_id, file_type, title, structured_json, validation_json, export_status, export_format, "
            "export_storage_path, export_bytes, export_content_type, export_job_id, export_expires_at, export_consumed_at, export_generation, metadata_json, created_at, updated_at, "
            "deleted, deleted_at, retention_until) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)"
        )
        params = (
            self.user_id,
            file_type,
            title,
            structured_json,
            validation_json,
            export_status,
            export_format,
            resolved_storage_path,
            export_bytes,
            export_content_type,
            export_job_id,
            export_expires_at,
            export_consumed_at,
            uuid4().hex,
            metadata_json,
            now,
            now,
            retention_until,
        )
        if connection is not None:
            if resolved_storage_path:
                self.backend.execute(
                    "DELETE FROM file_artifact_export_cleanup WHERE user_id = ? AND storage_path = ?",
                    (self.user_id, resolved_storage_path),
                    connection=connection,
                )
            res = self._execute_insert(q, params, connection=connection)
        else:
            with self.transaction() as conn:
                if resolved_storage_path:
                    self.backend.execute(
                        "DELETE FROM file_artifact_export_cleanup WHERE user_id = ? AND storage_path = ?",
                        (self.user_id, resolved_storage_path),
                        connection=conn,
                    )
                res = self._execute_insert(q, params, connection=conn)
        new_id = self._extract_lastrowid(res)
        if not new_id:
            raise DatabaseError("Failed to create file artifact")
        return self.get_file_artifact(new_id, connection=connection)

    def get_file_artifact(
        self, file_id: int, include_deleted: bool = False, *, connection: Any | None = None,
    ) -> CollectionsDatabase.FileArtifactRow:
        """Fetch a file artifact by id."""
        cond = "id = ? AND user_id = ?" + ("" if include_deleted else " AND deleted = 0")
        q = (
            "SELECT id, user_id, file_type, title, structured_json, validation_json, export_status, export_format, "  # nosec B608
            "export_storage_path, export_bytes, export_content_type, export_job_id, export_expires_at, export_consumed_at, export_generation, metadata_json, created_at, updated_at, retention_until "
            f"FROM file_artifacts WHERE {cond}"
        )
        row = self.backend.execute(q, (file_id, self.user_id), connection=connection).first
        if not row:
            raise KeyError("file_artifact_not_found")
        return CollectionsDatabase.FileArtifactRow(**row)

    def mark_file_export_queued(self, ref: FileExportRef, export_format: str, job_id: str) -> bool:
        """Attach the job without replacing an export that the worker already published."""
        result = self.backend.execute(
            "UPDATE file_artifacts SET export_status = 'pending', export_format = ?, export_job_id = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ? AND deleted = 0 AND export_generation = ? AND export_status = 'none'",
            (export_format, job_id, _utcnow_iso(), ref.file_id, self.user_id, ref.generation),
        )
        return result.rowcount > 0

    def update_file_artifact_export(
        self,
        file_id: int,
        *,
        export_status: str,
        expected_generation: str | None = None,
        export_format: str | None = None,
        export_storage_path: str | None = None,
        export_bytes: int | None = None,
        export_content_type: str | None = None,
        export_job_id: str | None = None,
        export_expires_at: str | None = None,
        export_consumed_at: str | None = None,
    ) -> CollectionsDatabase.FileArtifactRow:
        """Update export fields for a file artifact."""
        updated_at = _utcnow_iso()
        resolved_storage_path = None
        if export_storage_path is not None:
            resolved_storage_path = self.resolve_temp_output_storage_path(export_storage_path)
        q = (
            "UPDATE file_artifacts SET export_status = ?, export_format = ?, export_storage_path = ?, export_bytes = ?, "
            "export_content_type = ?, export_job_id = ?, export_expires_at = ?, export_consumed_at = ?, export_generation = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ? AND deleted = 0"
        )
        params = (
            export_status,
            export_format,
            resolved_storage_path,
            export_bytes,
            export_content_type,
            export_job_id,
            export_expires_at,
            export_consumed_at,
            uuid4().hex,
            updated_at,
            file_id,
            self.user_id,
        )
        with self.transaction() as conn:
            current = self._locked_file_export(conn, file_id)
            if current is None:
                raise KeyError("file_artifact_not_found")
            if expected_generation is not None and current["export_generation"] != expected_generation:
                raise FileExportChanged("file_export_changed")
            old = FileExportRef.from_record(current)
            if old.storage_path and old.storage_path != resolved_storage_path:
                if current["export_consumed_at"]:
                    # An already-claimed download can still be sending the retired bytes.
                    now_dt = self._export_instant(updated_at) or datetime.now(timezone.utc)
                    min_recover = now_dt + timedelta(seconds=_DEFAULT_EXPORT_RECOVERY_TTL_SECONDS)
                    expires_dt = self._export_instant(current["export_expires_at"])
                    fallback_due_at = (max(min_recover, expires_dt) if expires_dt else min_recover).isoformat()
                    self._queue_export_file(conn, old, fallback_due_at, preserve_existing=True)
                else:
                    self._queue_export_file(conn, old, updated_at)
            if resolved_storage_path:
                self.backend.execute(
                    "DELETE FROM file_artifact_export_cleanup WHERE user_id = ? AND storage_path = ?",
                    (self.user_id, resolved_storage_path),
                    connection=conn,
                )
            if self.backend.execute(q, params, connection=conn).rowcount <= 0:
                raise KeyError("file_artifact_not_found")
        if old.storage_path and old.storage_path != resolved_storage_path and not current["export_consumed_at"]:
            try:
                self.clean_export_file(old)
            except (*_COLLECTIONS_NONCRITICAL_EXCEPTIONS, StoragePathValidationError) as exc:
                logger.bind(error_type=type(exc).__name__).warning("files.export: retired file cleanup pending")
        return self.get_file_artifact(file_id)

    def _locked_file_export(self, conn: Any, file_id: int) -> dict[str, Any] | None:
        # SQLite transactions already hold a write reservation. PostgreSQL needs a row lock.
        query = (
            "SELECT id, export_storage_path, export_generation, export_expires_at, export_consumed_at "
            "FROM file_artifacts WHERE user_id = ? AND id = ?"
        )
        if self.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE"
        return self.backend.execute(query, (self.user_id, file_id), connection=conn).first

    def _unlink_export_file(self, storage_path: str) -> None:
        name = self.resolve_temp_output_storage_path(storage_path)
        (DatabasePaths.get_user_temp_outputs_dir(int(self.user_id)) / name).unlink()

    def track_detached_export(self, file_id: int, storage_path: str, *, due_at: str) -> FileExportRef:
        """Retain ownership of a private temporary file through interrupted cleanup."""
        ref = FileExportRef(file_id, self.resolve_temp_output_storage_path(storage_path), uuid4().hex)
        with self.transaction() as conn:
            self._queue_export_file(conn, ref, due_at)
        return ref

    def _queue_export_file(
        self,
        conn: Any,
        ref: FileExportRef,
        due_at: str,
        *,
        preserve_existing: bool = False,
    ) -> None:
        deadline = self._export_instant(due_at) or datetime.now(timezone.utc)
        due_at = deadline.isoformat()
        if preserve_existing:
            query = (
                "INSERT INTO file_artifact_export_cleanup (user_id, storage_path, file_id, generation, expected_expires_at, due_at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (user_id, storage_path) DO UPDATE SET "
                "file_id = excluded.file_id, generation = excluded.generation, expected_expires_at = excluded.expected_expires_at, "
                "due_at = CASE WHEN file_artifact_export_cleanup.file_id = excluded.file_id "
                "AND file_artifact_export_cleanup.generation = excluded.generation "
                "THEN file_artifact_export_cleanup.due_at ELSE excluded.due_at END"
            )
        else:
            query = (
                "INSERT INTO file_artifact_export_cleanup (user_id, storage_path, file_id, generation, expected_expires_at, due_at) "
                "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (user_id, storage_path) DO UPDATE SET "
                "file_id = excluded.file_id, generation = excluded.generation, expected_expires_at = excluded.expected_expires_at, "
                "due_at = CASE WHEN file_artifact_export_cleanup.file_id = excluded.file_id "
                "AND file_artifact_export_cleanup.generation = excluded.generation "
                "AND file_artifact_export_cleanup.due_at < excluded.due_at THEN file_artifact_export_cleanup.due_at "
                "ELSE excluded.due_at END"
            )
        self.backend.execute(
            query,
            (self.user_id, ref.storage_path, ref.file_id, ref.generation, ref.expires_at, due_at),
            connection=conn,
        )

    def request_export_cleanup(self, ref: FileExportRef, *, skip_tracked_consumed: bool = False) -> bool:
        """Keep this cleanup retryable even if the filesystem operation fails after a download."""
        with self.transaction() as conn:
            current = self._locked_file_export(conn, ref.file_id)
            if current and FileExportRef.from_record(current) == ref and ref.storage_path:
                if skip_tracked_consumed and current["export_consumed_at"]:
                    tracked = self.backend.execute(
                        "SELECT 1 FROM file_artifact_export_cleanup "
                        "WHERE user_id = ? AND storage_path = ? AND file_id = ? AND generation = ?",
                        (self.user_id, ref.storage_path, ref.file_id, ref.generation),
                        connection=conn,
                    ).first
                    if tracked:
                        return False
                self._queue_export_file(conn, ref, _utcnow_iso())
                return True
        return False

    def list_pending_export_cleanup(self, now_iso: str) -> list[FileExportRef]:
        cutoff = self._export_instant(now_iso)
        if cutoff is None:
            raise ValueError("invalid export cleanup cutoff")
        rows = self.backend.execute(
            "SELECT file_id AS id, storage_path AS export_storage_path, generation AS export_generation, "
            "expected_expires_at AS export_expires_at FROM file_artifact_export_cleanup WHERE user_id = ? AND due_at <= ?",
            (self.user_id, cutoff.isoformat()),
        ).rows
        return [FileExportRef.from_record(row) for row in rows]

    def clean_export_file(self, ref: FileExportRef, unlink: Callable[[str], None] | None = None) -> tuple[int, int]:
        """Unlink only the claimed generation. An error rolls back its cleanup record."""
        if not ref.storage_path:
            return 0, 0
        with self.transaction() as conn:
            current = self._locked_file_export(conn, ref.file_id)
            claimed = self.backend.execute(
                "DELETE FROM file_artifact_export_cleanup "
                "WHERE user_id = ? AND storage_path = ? AND file_id = ? AND generation = ? "
                "AND COALESCE(expected_expires_at, '') = COALESCE(?, '')",
                (self.user_id, ref.storage_path, ref.file_id, ref.generation, ref.expires_at),
                connection=conn,
            )
            if not claimed.rowcount:
                return 0, 0
            same = current is not None and FileExportRef.from_record(current) == ref
            # A reused historical name can also belong to a different artifact in this owner's store.
            other = self.backend.execute(
                "SELECT id FROM file_artifacts WHERE user_id = ? AND export_storage_path = ? AND id <> ? LIMIT 1",
                (self.user_id, ref.storage_path, ref.file_id),
                connection=conn,
            ).first
            deleted = 0
            if not other and (same or current is None or current["export_storage_path"] != ref.storage_path):
                try:
                    (unlink or self._unlink_export_file)(ref.storage_path)
                    deleted = 1
                except FileNotFoundError:
                    pass
            elif not same:
                return 0, 0
            if same:
                self.backend.execute(
                    "UPDATE file_artifacts SET export_status = 'none', export_storage_path = NULL, "
                    "export_expires_at = NULL, updated_at = ? WHERE user_id = ? AND id = ?",
                    (_utcnow_iso(), self.user_id, ref.file_id),
                    connection=conn,
                )
            return 1, deleted

    def consume_file_artifact_export(
        self,
        file_id: int,
        *,
        consumed_at: str,
        expected: FileExportRef | None = None,
        cleanup_due_at: str | None = None,
    ) -> bool:
        """Claim the exact ready, unexpired export that the response will serve."""
        with self.transaction() as conn:
            current = self._locked_file_export(conn, file_id)
            if not current or (expected is not None and FileExportRef.from_record(current) != expected):
                return False
            expires = self._export_instant(current["export_expires_at"])
            if expires and expires <= datetime.now(timezone.utc):
                return False
            result = self.backend.execute(
                "UPDATE file_artifacts SET export_consumed_at = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ? AND deleted = 0 AND export_status = 'ready' "
                "AND export_storage_path IS NOT NULL AND export_consumed_at IS NULL",
                (consumed_at, _utcnow_iso(), file_id, self.user_id),
                connection=conn,
            )
            if result.rowcount and cleanup_due_at:
                self._queue_export_file(conn, FileExportRef.from_record(current), cleanup_due_at)
            return result.rowcount > 0

    @staticmethod
    def _export_instant(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            instant = datetime.fromisoformat(value)
        except ValueError:
            return None
        if instant.tzinfo is None:
            instant = instant.replace(tzinfo=timezone.utc)
        return instant.astimezone(timezone.utc)

    def retire_file_artifact(self, ref: FileExportRef) -> bool:
        """Remove the observed artifact, retaining its requested disk cleanup after hard deletion."""
        with self.transaction() as conn:
            current = self._locked_file_export(conn, ref.file_id)
            if current is None or FileExportRef.from_record(current) != ref:
                return False
            if ref.storage_path:
                self._queue_export_file(conn, ref, _utcnow_iso())
            return (
                self.backend.execute(
                    "DELETE FROM file_artifacts WHERE id = ? AND user_id = ?",
                    (ref.file_id, self.user_id),
                    connection=conn,
                ).rowcount
                > 0
            )

    def delete_file_artifact(self, file_id: int, *, hard: bool = False) -> bool:
        """Delete a file artifact (soft delete by default)."""
        if hard:
            q = "DELETE FROM file_artifacts WHERE id = ? AND user_id = ?"
            res = self.backend.execute(q, (file_id, self.user_id))
            return res.rowcount > 0
        q = "UPDATE file_artifacts SET deleted = 1, deleted_at = ? WHERE id = ? AND user_id = ? AND deleted = 0"
        res = self.backend.execute(q, (_utcnow_iso(), file_id, self.user_id))
        return res.rowcount > 0

    def list_file_artifacts_for_purge(
        self,
        *,
        now_iso: str,
        soft_deleted_grace_days: int,
        include_retention: bool,
    ) -> dict[int, str | None]:
        """List artifact ids and paths eligible for retention or soft-delete purges."""
        refs = self.list_file_artifact_purge_refs(
            now_iso=now_iso,
            soft_deleted_grace_days=soft_deleted_grace_days,
            include_retention=include_retention,
        )
        return {ref.file_id: ref.storage_path for ref in refs}

    def list_file_artifact_purge_refs(
        self,
        *,
        now_iso: str,
        soft_deleted_grace_days: int,
        include_retention: bool,
    ) -> list[FileExportRef]:
        """List artifact ids and paths eligible for retention or soft-delete purges."""
        refs: dict[int, FileExportRef] = {}
        if include_retention:
            q = (
                "SELECT id, export_storage_path, export_generation, export_expires_at FROM file_artifacts "
                "WHERE user_id = ? AND retention_until IS NOT NULL AND retention_until <= ?"
            )
            try:
                cur = self.backend.execute(q, (self.user_id, now_iso))
                for row in cur.rows:
                    refs[row["id"]] = FileExportRef.from_record(row)
            except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
                logger.warning(f"file_artifacts.purge: retention scan failed: {exc}")
        try:
            now_dt = datetime.fromisoformat(str(now_iso).replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            logger.warning("file_artifacts.purge: invalid now_iso '{}': {}", now_iso, exc)
            now_dt = datetime.utcnow().replace(tzinfo=timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        cutoff = (now_dt - timedelta(days=soft_deleted_grace_days)).isoformat()
        q2 = (
            "SELECT id, export_storage_path, export_generation, export_expires_at FROM file_artifacts "
            "WHERE user_id = ? AND deleted = 1 AND deleted_at IS NOT NULL AND deleted_at <= ?"
        )
        try:
            cur2 = self.backend.execute(q2, (self.user_id, cutoff))
            for row in cur2.rows:
                refs[row["id"]] = FileExportRef.from_record(row)
        except _COLLECTIONS_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(f"file_artifacts.purge: soft-deleted scan failed: {exc}")
        return list(refs.values())

    def list_file_artifacts_expired_exports(self, *, now_iso: str) -> list[dict[str, Any]]:
        """List ready exports expired at this instant, including historical UTC offsets."""
        now = datetime.fromisoformat(now_iso)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        # Allow the full ISO offset range in the index scan, then compare precise instants.
        upper = (now.astimezone(timezone.utc) + timedelta(days=2)).date().isoformat()
        rows = self.backend.execute(
            "SELECT id, export_storage_path, export_format, export_bytes, export_content_type, export_job_id, "
            "export_expires_at, export_generation FROM file_artifacts WHERE user_id = ? AND export_status = 'ready' "
            "AND export_storage_path IS NOT NULL AND export_expires_at IS NOT NULL AND export_expires_at < ? "
            "AND (export_consumed_at IS NULL OR NOT EXISTS ("
            "SELECT 1 FROM file_artifact_export_cleanup c "
            "WHERE c.user_id = file_artifacts.user_id "
            "AND c.storage_path = file_artifacts.export_storage_path "
            "AND c.generation = file_artifacts.export_generation))",
            (self.user_id, upper),
        ).rows
        return [row for row in rows if (expires := self._export_instant(row["export_expires_at"])) and expires <= now]

    def delete_file_artifacts_by_ids(self, ids: list[int]) -> int:
        """Delete file artifacts by id list for the current user."""
        if not ids:
            return 0
        placeholders = ",".join(["?"] * len(ids))
        q = f"DELETE FROM file_artifacts WHERE user_id = ? AND id IN ({placeholders})"  # nosec B608
        res = self.backend.execute(q, tuple([self.user_id] + list(ids)))
        return int(res.rowcount or 0)
