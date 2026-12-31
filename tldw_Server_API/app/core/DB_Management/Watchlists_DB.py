"""
Watchlists_DB - Persistence for Watchlists (containers, sources, groups/tags, jobs, runs).

Tables (per-user, colocated with Media DB):
- watchlists(id, user_id, name, description, objective, domain, status,
             priority, tags_json, archived_at, deleted_at,
             restore_expires_at, created_at, updated_at)
- watchlist_sources(watchlist_id, source_id, created_at)
- sources(id, user_id, name, url, source_type, active, settings_json,
          last_scraped_at, etag, last_modified, status, created_at, updated_at)
- groups(id, user_id, name, description, parent_group_id)
- source_groups(source_id, group_id)
- tags(id, user_id, name) with UNIQUE(user_id, name)
- source_tags(source_id, tag_id)
- scrape_jobs(id, user_id, name, description, scope_json, schedule_expr,
              active, max_concurrency, per_host_delay_ms, retry_policy_json,
              output_prefs_json, schedule_timezone, watchlist_id, created_at,
              updated_at, last_run_at, next_run_at)
- scrape_runs(id, job_id, status, started_at, finished_at, stats_json,
              error_msg, log_path)
- scrape_run_items(run_id, media_id, source_id)
- scraped_items(id, run_id, job_id, source_id, media_id, media_uuid, url, title,
                summary, content, published_at, tags_json, status, reviewed,
                queued_for_briefing, created_at)
- watchlist_ia_experiment_events(id, user_id, variant, session_id, previous_tab,
                current_tab, transitions, visited_tabs_json, first_seen_at,
                last_seen_at, elapsed_ms, reached_target, created_at)
- watchlist_onboarding_events(id, user_id, session_id, event_type, event_at,
                details_json, created_at)
- watchlist_item_saved_views(id, user_id, watchlist_id, name, filters_json,
                sort, is_default, created_at, updated_at)
- watchlist_output_presets(id, user_id, name, description, output_prefs_json,
                is_default, created_at, updated_at)

Notes:
- Backed by DatabaseBackendFactory; default to per-user SQLite Media DB path.
- Provides minimal CRUD required by the API layer; scraping is implemented elsewhere.
- Watchlists outputs are stored in Collections outputs; legacy watchlist_outputs is retired.
"""

from __future__ import annotations

import contextlib
import functools
import json
import re
import sqlite3
import threading
from collections.abc import Callable, Generator, Iterable
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, NoReturn
from uuid import UUID, uuid4

from loguru import logger

from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.DB_Management.content_backend import (
    backend_target_key,
    get_content_backend,
    load_content_db_settings,
)
from tldw_Server_API.app.core.DB_Management.schema_once import ensure_once
from tldw_Server_API.app.core.DB_Management.watchlist_identities import (
    claim_watchlist_undo,
    discard_watchlist_undo,
    ensure_watchlist_identities,
    next_watchlist_id_sql,
)
from tldw_Server_API.app.core.exceptions import WatchlistSourceConflictError
from tldw_Server_API.app.core.Utils.keyword_identity import dedupe_keywords
from tldw_Server_API.app.core.Watchlists.briefing_delivery_state import (
    aggregate_delivery_stage,
    aggregate_delivery_status,
)

from .backends.base import BackendType, DatabaseBackend, DatabaseConfig, UniqueConstraintError
from .backends.base import DatabaseError as _DatabaseError
from .backends.factory import DatabaseBackendFactory
from .backends.query_utils import prepare_backend_statement
from .backends.sqlite_backend import SQLiteBackend
from .db_path_utils import DatabasePaths
from .smart_folders import refresh_scope
from .tag_identity import WATCHLIST_TAGS, ensure_tag_identity, match_tag_ids, tags_containing
from .tag_identity import ensure_tag_ids as ensure_owner_tag_ids
from .watchlist_deliveries import ensure_delivery_schema
from .watchlist_reader_schema import (
    ensure_reader_schema,
    ensure_smart_folder_schema,
    invalidate_reader_identity,
    next_reader_sequence,
)
from .watchlist_reader_state import ReaderConflict, ReaderState, ensure_reader_state_schema

# Unmigrated legacy rows remain available until their owner's locked cutover.
_READER_ELIGIBLE = """(si.ingestion_outcome = 'ingested' OR
    (si.user_id IS NULL AND si.ingestion_outcome IS NULL AND si.captured_outcome = 'ingested'))
    AND si.status <> 'ignored'"""

_READER_OWNER_READY = """EXISTS (
    SELECT 1 FROM watchlist_reader_owners o WHERE o.user_id = si.owner_id AND o.ready = 1
)"""
_READER_ITEM_COLUMNS = f"""
    si.id, si.run_id, si.job_id, si.source_id, si.media_id, si.media_uuid, si.url, si.title,
    si.summary, si.content, si.published_at, si.tags_json, si.status, si.reviewed, si.queued_for_briefing, si.created_at,
    si.uid, si.user_id, si.source_uid, si.monitor_uid, si.ingestion_outcome,
    si.delivery_key, si.arrival_seq, si.is_read, si.read_version, si.read_origin, si.review_writer,
    ({_READER_ELIGIBLE}) AS reader_eligible,
    {_READER_OWNER_READY} AS reader_ready
"""

_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS = (
    OSError,
    ValueError,
    TypeError,
    KeyError,
    RuntimeError,
    AttributeError,
    ConnectionError,
    TimeoutError,
    sqlite3.IntegrityError,
    json.JSONDecodeError,
)

_OVERVIEW_HEALTHY_SOURCE_STATUSES = frozenset({"ok", "healthy", "ready", "running", "pending", "queued", "deferred"})
_OVERVIEW_DEGRADED_SOURCE_STATUSES = frozenset(
    {"backoff", "stale", "warning", "error", "failed", "unreachable", "forum disabled"}
)


def _normalize_run_status_filter(status: str | Iterable[str] | None) -> list[str]:
    """Normalize exact or comma-separated run status filters, expanding 'completed' -> 'succeeded'."""
    if status is None:
        return []
    raw_items: list[str]
    if isinstance(status, str):
        raw_items = status.split(",")
    else:
        raw_items = []
        for entry in status:
            raw_items.extend(str(entry).split(","))
    normalized: list[str] = []
    for item in raw_items:
        token = item.strip().lower()
        if not token:
            continue
        if token == "completed":
            for alias in ("completed", "succeeded"):
                if alias not in normalized:
                    normalized.append(alias)
        elif token not in normalized:
            normalized.append(token)
    return normalized


def _normalize_overview_source_status(status: str | None) -> str:
    text = re.sub(r"[_-]+", " ", str(status or "").strip().lower())
    return re.sub(r"\s+", " ", text)


def _parse_iso_timestamp_utc(value: str | None) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _run_stats_has_source_error(stats: dict[str, Any]) -> bool:
    raw_count = stats.get("source_errors")
    try:
        if raw_count is not None and float(raw_count) > 0:
            return True
    except (TypeError, ValueError):
        pass
    statuses = stats.get("source_statuses")
    if isinstance(statuses, list):
        for entry in statuses:
            if not isinstance(entry, dict):
                continue
            status_val = str(entry.get("status") or "").strip().lower()
            if status_val.startswith("error") or status_val.startswith("partial:"):
                return True
    return False


# Publish time for ordering. Text that could not be read as a date does not sort;
# those rows use collection time instead.
_ITEM_PUBLISHED_SQL = (
    "CASE WHEN SUBSTR(si.published_at, 1, 1) BETWEEN '0' AND '9' THEN si.published_at ELSE si.created_at END"
)

_DEFAULT_WATCHLIST_NAME = "Imported Watchlist"
_WEBSUB_OPEN_STATES = ("pending", "verified", "subscribe_failed", "unsubscribing", "unsubscribe_failed")
# Older callbacks can still finish their own cancellation. Only the newest token
# for an owner/feed may receive deliveries or negotiate a positive lease.
_WEBSUB_GENERATION = (
    "FROM feed_websub_subscriptions s WHERE (s.state IN ('unsubscribing','unsubscribe_failed','unsubscribed') "
    "OR NOT EXISTS (SELECT 1 FROM feed_websub_subscriptions newer "
    "WHERE newer.user_id = s.user_id AND newer.source_id = s.source_id AND newer.id > s.id))"
)
_WEBSUB_CALLBACK_ROWS = "SELECT s.* " + _WEBSUB_GENERATION
_WEBSUB_OWNERS = "SELECT DISTINCT s.user_id " + _WEBSUB_GENERATION + " AND s.state IN (?,?,?,?,?)"
_UNSCOPED_SOURCE_SQL = (
    "user_id = ? AND NOT EXISTS (SELECT 1 FROM watchlist_sources ws WHERE ws.source_id = sources.id)"
)
# Batch size for IN(...) lookups; 900 parameters stays below SQLite's 999 host-parameter limit.
_SOURCE_TAG_BATCH_CHUNK = 900
_VALID_WATCHLIST_DOMAINS = {"cti_osint", "news", "sports", "culture", "creator", "general"}
_VALID_WATCHLIST_STATUSES = {"active", "paused", "archived"}
_VALID_WATCHLIST_PRIORITIES = {"low", "medium", "high", "critical"}
_VALID_CONTENT_ALERT_RULE_KINDS = {"keyword", "phrase", "regex", "descriptor", "classification", "entity", "ioc", "cve"}
_VALID_CONTENT_ALERT_MATCH_MODES = {"contains", "exact", "regex"}
_VALID_CONTENT_ALERT_SEVERITIES = {"info", "low", "medium", "high", "critical"}
_VALID_CONTENT_ALERT_STATUSES = {"unread", "read", "dismissed"}
_VALID_ITEM_SAVED_VIEW_FILTER_KEYS = {
    "run_id",
    "job_id",
    "source_id",
    "group_id",
    "status",
    "reviewed",
    "is_read",
    "queued_for_briefing",
    "q",
    "search",
    "since",
    "until",
    "has_alert",
    "alert_status",
    "alert_severity",
    "alert_rule_id",
    "smart_filter",
}
_VALID_ITEM_SAVED_VIEW_SMART_FILTERS = {"all", "today", "today_unread", "todayUnread", "unread", "reviewed", "queued"}
_OUTPUT_PRESET_TEMPLATE_KEYS = {"default_name", "default_version", "default_format"}
_OUTPUT_PRESET_RETENTION_KEYS = {"default_seconds", "temporary_seconds"}
_OUTPUT_PRESET_DELIVERY_CHANNEL_KEYS = {"email", "chatbook"}
_OUTPUT_PRESET_AUTO_OUTPUT_KEYS = {"enabled", "type", "format", "template_name", "template_version"}
_OUTPUT_PRESET_TOP_LEVEL_KEYS = {
    "generate_audio",
    "audio_voice",
    "audio_speed",
    "target_audio_minutes",
    "background_audio_uri",
    "voice_map",
    "retention_days",
    "template_name",
    "delivery_config",
}
_NESTED_REGEX_QUANTIFIER_RE = re.compile(
    r"\((?:[^()\\]|\\.)*(?:\*|\+|\{\d+(?:,\d*)?\})(?:[^()\\]|\\.)*\)\s*(?:\*|\+|\{\d+(?:,\d*)?\})"
)


def normalize_published_at(value: str | None) -> str | None:
    """Return a feed's publish date as UTC ISO-8601, or None when it cannot be read.

    Feeds mix ISO-8601 (Atom) and RFC-822 (RSS) text; a single format lets SQL order by it.
    """
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def _utcnow_iso() -> str:
    return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()


class WatchlistJobChangedError(RuntimeError):
    """The Watchlist job no longer matches the snapshot used to prepare a write."""


class WatchlistJobIdentityConflictError(WatchlistJobChangedError, ValueError):
    """A deleted-job undo record conflicts with an active or ambiguous job identity."""


def parse_alert_expiry(metadata: dict[str, Any] | None) -> datetime | None:
    """Read an optional absolute expiry, rejecting local times with no UTC offset."""
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise ValueError("metadata_must_be_object")
    value = metadata.get("alert_expires_at")
    if value is None:
        return None
    try:
        expiry = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("invalid_alert_expires_at") from None
    if expiry.tzinfo is None:
        raise ValueError("alert_expires_at_requires_timezone")
    return expiry


def _escape_like_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _looks_like_nested_quantifier(pattern: str) -> bool:
    return bool(_NESTED_REGEX_QUANTIFIER_RE.search(pattern))


@dataclass
class WatchlistRow:
    id: int
    user_id: str
    name: str
    description: str | None
    objective: str | None
    domain: str
    status: str
    priority: str
    tags_json: str | None
    created_at: str
    updated_at: str
    archived_at: str | None = None
    deleted_at: str | None = None
    restore_expires_at: str | None = None
    paused_job_ids_json: str | None = None
    uid: str = ""


@dataclass
class SourceRow:
    id: int
    user_id: str
    name: str
    url: str
    source_type: str
    active: int
    settings_json: str | None
    last_scraped_at: str | None
    etag: str | None
    last_modified: str | None
    defer_until: str | None
    status: str | None
    consec_not_modified: int | None
    consec_errors: int | None
    created_at: str
    updated_at: str
    tags: list[str]
    was_created: bool = False
    last_success_at: str | None = None
    was_attached: bool = False
    uid: str = ""


def _collections_feed_binding(source: SourceRow) -> str:
    return json.dumps([source.id, source.created_at])


@dataclass
class GroupRow:
    id: int
    user_id: str
    name: str
    description: str | None
    parent_group_id: int | None
    uid: str = ""


@dataclass
class TagRow:
    id: int
    user_id: str
    name: str


@dataclass
class JobRow:
    id: int
    user_id: str
    name: str
    description: str | None
    scope_json: str | None
    schedule_expr: str | None
    schedule_timezone: str | None
    active: int
    max_concurrency: int | None
    per_host_delay_ms: int | None
    retry_policy_json: str | None
    output_prefs_json: str | None
    job_filters_json: str | None
    created_at: str
    updated_at: str
    last_run_at: str | None
    next_run_at: str | None
    wf_schedule_id: str | None = None
    watchlist_id: int | None = None
    collections_feed_binding_json: str | None = None
    watchlist_uid: str | None = None
    uid: str = ""

    def belongs_to_collections_feed(self, source: SourceRow) -> bool:
        return (
            self.user_id == source.user_id
            and self.collections_feed_binding_json == _collections_feed_binding(source)
        )


@dataclass
class RunRow:
    id: int
    job_id: int
    status: str
    started_at: str | None
    finished_at: str | None
    stats_json: str | None
    error_msg: str | None
    log_path: str | None


_VALID_BRIEFING_ARTIFACT_STATUSES = {"running", "ready", "failed", "cancelled"}
_VALID_BRIEFING_DELIVERY_STATUSES = {
    "not_configured",
    "waiting_for_artifacts",
    "delivering",
    "delivered",
    "partially_delivered",
    "failed",
    "unknown",
}
_BRIEFING_OCCURRENCE_FIELD_OMITTED = object()
_VALID_BRIEFING_ATTEMPT_ADAPTERS = {"audio", "email", "chatbook"}
_VALID_BRIEFING_ATTEMPT_STATES = {
    "intent",
    "queued",
    "sending",
    "successful",
    "partial",
    "failed",
    "unknown",
    "cancelled",
}
_ACTIVE_BRIEFING_ATTEMPT_STATES = {"intent", "queued", "sending"}


@dataclass
class BriefingOccurrenceRow:
    id: int
    user_id: str
    job_id: int
    run_id: int
    occurrence_key: str
    contract_json: str
    stages_json: str
    artifact_status: str
    delivery_status: str
    output_id: int | None
    audio_task_id: str | None
    delivery_task_id: str | None
    selected_count: int
    omitted_count: int
    created_at: str
    updated_at: str


@dataclass
class BriefingAttemptRow:
    """One atomic adapter attempt for a logical briefing artifact version."""

    id: int
    user_id: str
    occurrence_id: int
    artifact_version: int
    adapter: str
    attempt: int
    state: str
    requested_stage: str | None
    scheduler_task_id: str | None
    request_id: str | None
    workflow_run_id: str | None
    artifact_id: str | None
    code: str | None
    created_at: str
    updated_at: str


@dataclass
class ScrapedItemRow:
    id: int
    run_id: int | None
    job_id: int | None
    source_id: int
    media_id: int | None
    media_uuid: str | None
    url: str | None
    title: str | None
    summary: str | None
    content: str | None
    published_at: str | None
    tags_json: str | None
    status: str
    reviewed: int
    queued_for_briefing: int
    created_at: str
    alert_summary: dict[str, Any] | None = None
    uid: str = ""
    user_id: str | None = None
    source_uid: str | None = None
    monitor_uid: str | None = None
    ingestion_outcome: str | None = None
    delivery_key: str | None = None
    arrival_seq: int | None = None
    is_read: bool = False
    read_version: int = 0
    read_origin: str | None = None
    review_writer: int = 0
    reader_eligible: bool = False
    reader_ready: bool = False
    read_result: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        """Normalize SQLite's integer boolean to match PostgreSQL."""
        self.is_read = bool(self.is_read)
        self.reader_eligible = bool(self.reader_eligible)
        self.reader_ready = bool(self.reader_ready)

    def tags(self) -> list[str]:
        if not self.tags_json:
            return []
        try:
            data = json.loads(self.tags_json)
            if isinstance(data, list):
                return [str(t) for t in data if isinstance(t, str)]
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            return []
        return []


@dataclass
class WatchlistContentAlertRuleRow:
    id: int
    user_id: str
    watchlist_id: int
    name: str
    enabled: int
    rule_kind: str
    match_mode: str
    pattern: str
    severity: str
    source_constraints_json: str | None
    metadata_json: str | None
    created_at: str
    updated_at: str
    classification: str | None = None
    descriptor: str | None = None
    entity_type: str | None = None


@dataclass
class WatchlistContentAlertRow:
    id: int
    user_id: str
    watchlist_id: int
    rule_id: int
    item_id: int
    run_id: int
    job_id: int
    source_id: int
    severity: str
    status: str
    title: str | None
    snippet: str | None
    matched_text: str | None
    evidence_json: str | None
    dedupe_key: str
    created_at: str
    read_at: str | None = None
    dismissed_at: str | None = None


@dataclass
class WatchlistItemSavedViewRow:
    id: int
    user_id: str
    watchlist_id: int
    name: str
    filters_json: str
    sort: str
    is_default: int
    created_at: str
    updated_at: str


@dataclass
class WatchlistOutputPresetRow:
    id: int
    user_id: str
    name: str
    description: str | None
    output_prefs_json: str
    is_default: int
    created_at: str
    updated_at: str


@dataclass
class WebSubRow:
    id: int
    user_id: str
    source_id: int
    hub_url: str
    topic_url: str
    callback_token: str
    secret: str
    state: str
    lease_seconds: int | None
    verified_at: str | None
    expires_at: str | None
    last_push_at: str | None
    created_at: str
    updated_at: str
    uid: str = ""
    source_uid: str = ""


@dataclass
class WatchlistIaExperimentEventRow:
    id: int
    user_id: str
    variant: str
    session_id: str
    previous_tab: str | None
    current_tab: str
    transitions: int
    visited_tabs_json: str
    first_seen_at: str | None
    last_seen_at: str | None
    elapsed_ms: int | None
    reached_target: int
    created_at: str


@dataclass
class WatchlistOnboardingEventRow:
    id: int
    user_id: str
    session_id: str
    event_type: str
    event_at: str
    details_json: str
    created_at: str


def _pin_watchlists_public_operation(method):
    @functools.wraps(method)
    def wrapper(self: "WatchlistsDatabase", *args: Any, **kwargs: Any):
        with self._operation_backend_pin():
            return method(self, *args, **kwargs)

    return wrapper


def _decorate_watchlists_public_operations(cls: type["WatchlistsDatabase"]) -> type["WatchlistsDatabase"]:
    for name, attribute in list(vars(cls).items()):
        if name.startswith("_") or name in {"ensure_schema", "transaction"}:
            continue
        if isinstance(attribute, (classmethod, staticmethod, property)):
            continue
        if not callable(attribute):
            continue
        setattr(cls, name, _pin_watchlists_public_operation(attribute))
    return cls


# Spans the whole of ensure_schema(): the first table it creates through the
# last, so a partially built database fails verification.
_WATCHLISTS_REQUIRED_TABLES = (
    "sources",
    "watchlists",
    "scrape_jobs",
    "scraped_items",
    "feed_websub_subscriptions",
    "deleted_jobs",
    "watchlist_defaults",
    "watchlist_undo_conflicts",
    "watchlist_identity_highwater",
    "watchlist_legacy_source_ids",
)
_SAVED_VIEW_DEFAULT_INDEX = "ux_watchlist_item_saved_views_default"
_OUTPUT_PRESET_DEFAULT_INDEX = "ux_watchlist_output_presets_default"

_WATCHLIST_RETIREMENT_RLS_DDL = """
    ALTER TABLE watchlist_schedule_retirements ENABLE ROW LEVEL SECURITY;
    ALTER TABLE watchlist_schedule_retirements FORCE ROW LEVEL SECURITY;
    DROP POLICY IF EXISTS watchlist_retirements_owner ON watchlist_schedule_retirements;
    CREATE POLICY watchlist_retirements_owner ON watchlist_schedule_retirements
        USING (user_id = NULLIF(current_setting('app.current_user_id', true), ''))
        WITH CHECK (user_id = NULLIF(current_setting('app.current_user_id', true), ''));
    DROP POLICY IF EXISTS watchlist_retirements_discovery ON watchlist_schedule_retirements;
    CREATE POLICY watchlist_retirements_discovery ON watchlist_schedule_retirements
        FOR SELECT USING (
            NULLIF(current_setting('app.current_user_id', true), '') IS NULL
            AND current_setting('app.is_admin', true) = '1'
        );
"""

# Complete read/write dependencies of published-cluster Watchlists evaluation,
# including the notification insert's readback (not the generic startup sentinel).
_CLUSTER_WATCHLIST_COLUMNS = {
    "watchlist_clusters": {"job_id", "cluster_id", "created_at"},
    "scrape_jobs": {"id", "user_id"},
    "claim_clusters": {"id", "user_id", "canonical_claim_text", "updated_at", "watchlist_count"},
    "claim_cluster_membership": {"cluster_id"},
    "claims_notifications": {
        "id",
        "user_id",
        "kind",
        "target_user_id",
        "target_review_group",
        "resource_type",
        "resource_id",
        "payload_json",
        "created_at",
        "delivered_at",
    },
}


@_decorate_watchlists_public_operations
class WatchlistsDatabase:
    # Keep track of schema initialization per DB path to avoid redundant ALTER checks/noise
    _schema_init_keys: set[str] = set()

    def __init__(self, user_id: int | str, backend: DatabaseBackend | None = None):
        self.user_id = str(user_id)
        self._local = threading.local()
        self._backend_refresh_suspended = False
        db_key: str | None = None
        self._backend: DatabaseBackend
        self._uses_shared_content_backend = False
        if backend is None:
            backend, db_key, uses_shared_backend = self._resolve_backend()
            self._uses_shared_content_backend = uses_shared_backend
        else:
            # Use the backend target, not object identity, so Python id reuse cannot
            # skip schema setup for a fresh externally supplied database.
            db_key = self._backend_target_key(backend) if getattr(backend, "config", None) else None
        self._backend = backend
        # De-duplicate schema ensures across startup/requests
        if db_key:
            self._ensure_schema_for_key(self._backend, db_key)
        else:
            # If we couldn't derive a key, fall back to ensuring schema once here
            self._ensure_schema_and_tag_identity()

    @classmethod
    def for_user(cls, user_id: int | str) -> WatchlistsDatabase:
        return cls(user_id=user_id)

    @classmethod
    def open_existing(
        cls,
        *,
        user_id: str,
        backend: DatabaseBackend,
    ) -> WatchlistsDatabase | None:
        """Borrow validated Media storage without creating or repairing schema.

        Only missing evaluator tables/columns mean absence. Access/storage errors
        propagate to the caller's best-effort boundary. The caller retains backend
        ownership; this handle never resolves global routing or closes storage.
        """
        for table, required in _CLUSTER_WATCHLIST_COLUMNS.items():
            if backend.backend_type == BackendType.POSTGRESQL:
                # information_schema hides inaccessible tables/columns, conflating
                # permission denial with absence. pg_catalog does not filter ACLs.
                columns = backend.execute(
                    "SELECT a.attname AS name FROM pg_catalog.pg_attribute a "
                    "JOIN pg_catalog.pg_class c ON c.oid = a.attrelid "
                    "JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace "
                    "WHERE n.nspname = 'public' AND c.relname = ? "
                    "AND c.relkind IN ('r', 'p') AND a.attnum > 0 AND NOT a.attisdropped",
                    (table,),
                ).rows
            else:
                columns = backend.get_table_info(table)
            if not required.issubset({column["name"] for column in columns}):
                return None

        # Resolve actual read privileges without loading any rows or claim text.
        for table, required in _CLUSTER_WATCHLIST_COLUMNS.items():
            identifiers = ", ".join(backend.escape_identifier(column) for column in sorted(required))
            probe = "SELECT {columns} FROM {table} WHERE 1 = 0"
            backend.execute(
                probe.replace("{columns}", identifiers).replace("{table}", backend.escape_identifier(table))
            )

        return cls._borrow_backend(user_id, backend)

    @classmethod
    def _borrow_backend(cls, user_id: str, backend: DatabaseBackend) -> WatchlistsDatabase:
        instance = cls.__new__(cls)
        instance.user_id = user_id
        instance._local = threading.local()
        instance._backend = backend
        instance._backend_refresh_suspended = False
        # All properties, decorated operations and transactions share this pin:
        # _refresh_backend_if_needed returns _backend without resolving globals.
        instance._uses_shared_content_backend = False
        return instance

    @staticmethod
    def shared_retirement_backend() -> DatabaseBackend | None:
        parser = load_comprehensive_config()
        if load_content_db_settings(parser).backend_type != BackendType.POSTGRESQL:
            return None
        backend: DatabaseBackend | None = get_content_backend(parser)
        if backend is None or backend.backend_type != BackendType.POSTGRESQL:
            raise _DatabaseError("Watchlists retirement content backend unavailable")
        return backend

    @staticmethod
    def _prepare_shared_retirement_journal(backend: DatabaseBackend) -> bool:
        state = backend.execute(
            "SELECT c.relrowsecurity AND c.relforcerowsecurity AND "
            "(SELECT count(*) FROM pg_catalog.pg_policy p WHERE p.polrelid = c.oid AND "
            "((p.polname = 'watchlist_retirements_owner' AND p.polcmd = '*') OR "
            "(p.polname = 'watchlist_retirements_discovery' AND p.polcmd = 'r'))) = 2 AS ready "
            "FROM pg_catalog.pg_class c WHERE c.oid = to_regclass('watchlist_schedule_retirements')"
        ).first
        if state is None:
            return False
        # Recovery can encounter an existing journal before Watchlists schema setup.
        if not state["ready"]:
            backend.create_tables(_WATCHLIST_RETIREMENT_RLS_DDL)
        return True

    @staticmethod
    def list_shared_retirement_owners(backend: DatabaseBackend) -> list[str]:
        if not WatchlistsDatabase._prepare_shared_retirement_journal(backend):
            return []
        rows = backend.execute("SELECT DISTINCT user_id FROM watchlist_schedule_retirements ORDER BY user_id").rows
        return [str(row["user_id"]) for row in rows]

    @classmethod
    @contextlib.contextmanager
    def open_retirement_store(
        cls, user_id: int, *, shared_backend: DatabaseBackend | None,
    ) -> Generator[WatchlistsDatabase | None, None, None]:
        if shared_backend is not None:
            yield cls._borrow_backend(str(user_id), shared_backend)
            return
        path = DatabasePaths.resolve_user_base_directory(user_id) / DatabasePaths.MEDIA_DB_NAME
        config = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=str(path))
        with SQLiteBackend.open_existing(config) as backend:
            if backend is None or not backend.table_exists("watchlist_schedule_retirements"):
                yield None
            else:
                yield cls._borrow_backend(str(user_id), backend)

    @property
    def backend(self) -> DatabaseBackend:
        pinned_backend = getattr(self._local, "backend_pin", None)
        if pinned_backend is not None:
            return pinned_backend
        return self._refresh_backend_if_needed()

    def _refresh_backend_if_needed(self) -> DatabaseBackend:
        if not self._uses_shared_content_backend:
            return self._backend
        if self._backend_refresh_suspended:
            return self._backend

        current_key = self._backend_target_key(self._backend)
        refreshed_backend, refreshed_key, uses_shared_backend = self._resolve_backend()
        self._uses_shared_content_backend = uses_shared_backend
        self._backend = refreshed_backend
        if (
            uses_shared_backend
            and refreshed_backend.backend_type == BackendType.POSTGRESQL
            and refreshed_key != current_key
        ):
            self._ensure_schema_for_key(refreshed_backend, refreshed_key)
        return self._backend

    def _backend_target_key(self, backend: DatabaseBackend | None) -> str | None:
        return backend_target_key(backend)

    def _ensure_schema_for_key(self, backend: DatabaseBackend, db_key: str | None) -> None:
        # A restored or recreated SQLite file may have reused a cached database path.
        if not db_key or (
            db_key in WatchlistsDatabase._schema_init_keys
            and (backend.backend_type != BackendType.SQLITE or backend.table_exists("watchlist_reader_owners"))
        ):
            return
        previous_suspend = self._backend_refresh_suspended
        self._backend_refresh_suspended = True
        try:
            self._backend = backend
            self._ensure_schema_deduplicated()
        finally:
            self._backend_refresh_suspended = previous_suspend
        WatchlistsDatabase._schema_init_keys.add(db_key)

    def _watchlists_schema_present(self) -> bool:
        """Cheap check that this database still has the watchlists tables.

        Checks a set spanning the whole of ``ensure_schema()`` rather than one
        table, so a database holding only part of the schema is rebuilt instead
        of being accepted. ``deleted_jobs`` is the last table the routine
        creates, which makes it the strongest single signal that a previous run
        got all the way through. The default indexes distinguish older databases
        that already contained all the tables.

        Failures propagate to :func:`ensure_once`, which logs them and rebuilds.
        """
        required_names = (*_WATCHLISTS_REQUIRED_TABLES, _SAVED_VIEW_DEFAULT_INDEX, _OUTPUT_PRESET_DEFAULT_INDEX)
        rows = self._backend.execute(
            "SELECT name FROM sqlite_master WHERE (type='table' AND name IN "
            "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)) OR (type='index' AND name IN (?, ?))",
            required_names,
        )
        # QueryResult yields dict rows, so the column has to be named:
        # row[0] raises KeyError, which ensure_once() swallows as "absent"
        # and then replays the whole schema on every single call.
        found = {row["name"] for row in rows}
        return found.issuperset(required_names)

    def _ensure_schema_deduplicated(self) -> None:
        """Ensure the schema, going through the process-wide memo when possible.

        PostgreSQL has no ``sqlite_path`` for :func:`ensure_once` to identify the
        database by, so it keeps using the class-level target-key memo; routing
        it here anyway would fall through to the full DDL on every call.
        """
        if self._backend.backend_type == BackendType.POSTGRESQL:
            self._ensure_schema_and_tag_identity()
            return
        ensure_once(
            "watchlists",
            getattr(getattr(self._backend, "config", None), "sqlite_path", None),
            self._ensure_schema_and_tag_identity,
            verify=self._watchlists_schema_present,
        )

    def _ensure_schema_and_tag_identity(self) -> None:
        self.ensure_schema()
        ensure_tag_identity(self.backend, WATCHLIST_TAGS)
        self._normalize_stored_publish_dates()
        self._label_auto_paused_sources()

    def _normalize_stored_publish_dates(self) -> None:
        """Convert publish dates stored as feed text, so they order with new rows.

        Text that cannot be read is kept; ordering uses collection time for it.
        """
        rows = self.backend.execute(
            "SELECT id, published_at FROM scraped_items "
            "WHERE published_at IS NOT NULL AND SUBSTR(published_at, 1, 1) NOT BETWEEN '0' AND '9'"
        ).rows
        updates = [(iso, row["id"]) for row in rows if (iso := normalize_published_at(row["published_at"]))]
        if updates:
            with self.backend.transaction() as connection:
                self.backend.execute_many(
                    "UPDATE scraped_items SET published_at = ? WHERE id = ?", updates, connection=connection
                )

    def _label_auto_paused_sources(self) -> None:
        """Label feeds that were switched off for repeated errors before ``paused`` existed."""
        self.backend.execute(
            "UPDATE sources SET status = REPLACE(status, 'error', 'paused') "
            "WHERE active = 0 AND consec_errors >= 10 AND SUBSTR(status, 1, 5) = 'error'",
            (),
        )

    def ensure_schema_once(self) -> None:
        """Ensure the schema, skipping the work when it is demonstrably present.

        ``ensure_schema()`` issues roughly sixty DDL statements, and the FastAPI
        dependency called it on every request.

        The constructor's ``_schema_init_keys`` memo is not sufficient on its
        own here: for SQLite its key is just the database path, so a database
        deleted and recreated at that path (test fixtures do exactly this) keeps
        a stale entry and the schema would be skipped when it no longer exists.
        A catalogue lookup confirms the tables really are there, and is still far
        cheaper than replaying the schema.

        Construction goes through the same memo, so the first request for a
        database does not run the setup twice.
        """
        if self._backend.backend_type == BackendType.POSTGRESQL:
            self._ensure_schema_for_key(
                self._backend, self._backend_target_key(self._backend)
            )
            return
        self._ensure_schema_deduplicated()

    @contextlib.contextmanager
    def _operation_backend_pin(self) -> Generator[DatabaseBackend, None, None]:
        previous_backend = getattr(self._local, "backend_pin", None)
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
        previous_backend = getattr(self._local, "backend_pin", None)
        outer = not hasattr(self._local, "folder_dispatch")
        if outer:
            self._local.folder_dispatch = False
        self._local.backend_pin = backend
        try:
            with backend.transaction() as conn:
                yield conn
        finally:
            if outer:
                dispatch = self._local.folder_dispatch
                del self._local.folder_dispatch
            if previous_backend is None:
                with contextlib.suppress(AttributeError):
                    del self._local.backend_pin
            else:
                self._local.backend_pin = previous_backend
        if outer and dispatch:
            from ..Watchlists.folder_jobs import dispatch_pending

            dispatch_pending(self)

    def request_folder_dispatch(self) -> None:
        """Wake the Jobs outbox only after the outer owner transaction commits."""
        self._local.folder_dispatch = True

    def _resolve_backend(self) -> tuple[DatabaseBackend, str | None, bool]:
        resolved = get_content_backend(load_comprehensive_config())
        if resolved is not None:
            return resolved, self._backend_target_key(resolved), True

        db_path = str(DatabasePaths.get_media_db_path(int(self.user_id)))
        cfg = DatabaseConfig(backend_type=BackendType.SQLITE, sqlite_path=db_path)
        return DatabaseBackendFactory.create_backend(cfg), f"sqlite:{db_path}", False

    def _execute_insert(
        self, query: str, params: tuple[Any, ...], connection: Any | None = None
    ) -> Any:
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
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            return None
        return None

    def ensure_schema(self) -> None:
        backend = self.backend
        postgres = backend.backend_type == BackendType.POSTGRESQL
        if postgres:
            ddl = """
            CREATE TABLE IF NOT EXISTS sources (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                url TEXT NOT NULL,
                source_type TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                settings_json TEXT,
                last_scraped_at TEXT,
                etag TEXT,
                last_modified TEXT,
                defer_until TEXT,
                status TEXT,
                consec_not_modified INTEGER NOT NULL DEFAULT 0,
                consec_errors INTEGER NOT NULL DEFAULT 0,
                last_success_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sources_user ON sources(user_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_sources_user_url ON sources(user_id, url);

            CREATE TABLE IF NOT EXISTS watchlists (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                objective TEXT,
                domain TEXT NOT NULL DEFAULT 'general',
                status TEXT NOT NULL DEFAULT 'active',
                priority TEXT NOT NULL DEFAULT 'medium',
                tags_json TEXT,
                archived_at TEXT,
                deleted_at TEXT,
                restore_expires_at TEXT,
                paused_job_ids_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_watchlists_user_status ON watchlists(user_id, status);
            CREATE INDEX IF NOT EXISTS idx_watchlists_user_deleted ON watchlists(user_id, deleted_at);

            CREATE TABLE IF NOT EXISTS watchlist_sources (
                watchlist_id BIGINT NOT NULL,
                source_id BIGINT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (watchlist_id, source_id)
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_sources_watchlist ON watchlist_sources(watchlist_id);
            CREATE INDEX IF NOT EXISTS idx_watchlist_sources_source ON watchlist_sources(source_id);

            CREATE TABLE IF NOT EXISTS groups (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                parent_group_id BIGINT
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_groups_user_name ON groups(user_id, name);

            CREATE TABLE IF NOT EXISTS source_groups (
                source_id BIGINT NOT NULL,
                group_id BIGINT NOT NULL,
                UNIQUE (source_id, group_id)
            );

            CREATE TABLE IF NOT EXISTS tags (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                UNIQUE (user_id, name)
            );
            CREATE TABLE IF NOT EXISTS source_tags (
                source_id BIGINT NOT NULL,
                tag_id BIGINT NOT NULL,
                UNIQUE (source_id, tag_id)
            );

            CREATE TABLE IF NOT EXISTS scrape_jobs (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                scope_json TEXT,
                schedule_expr TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                max_concurrency INTEGER,
                per_host_delay_ms INTEGER,
                retry_policy_json TEXT,
                output_prefs_json TEXT,
                job_filters_json TEXT,
                schedule_timezone TEXT,
                watchlist_id BIGINT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_run_at TEXT,
                next_run_at TEXT,
                wf_schedule_id TEXT,
                collections_feed_binding_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_user ON scrape_jobs(user_id);

            CREATE TABLE IF NOT EXISTS watchlist_schedule_retirements (
                user_id TEXT NOT NULL,
                job_id BIGINT NOT NULL,
                schedule_id TEXT NOT NULL,
                PRIMARY KEY (user_id, job_id, schedule_id)
            );

            CREATE TABLE IF NOT EXISTS scrape_runs (
                id BIGSERIAL PRIMARY KEY,
                job_id BIGINT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                stats_json TEXT,
                error_msg TEXT,
                log_path TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_runs_job ON scrape_runs(job_id);

            CREATE TABLE IF NOT EXISTS watchlist_briefing_occurrences (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                job_id BIGINT NOT NULL,
                run_id BIGINT NOT NULL,
                occurrence_key TEXT NOT NULL,
                contract_json TEXT NOT NULL,
                stages_json TEXT NOT NULL,
                artifact_status TEXT NOT NULL,
                delivery_status TEXT NOT NULL,
                output_id BIGINT,
                audio_task_id TEXT,
                delivery_task_id TEXT,
                selected_count INTEGER NOT NULL DEFAULT 0,
                omitted_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (user_id, occurrence_key)
            );
            CREATE INDEX IF NOT EXISTS idx_briefing_occurrences_user_job
                ON watchlist_briefing_occurrences(user_id, job_id);
            CREATE INDEX IF NOT EXISTS idx_briefing_occurrences_run
                ON watchlist_briefing_occurrences(run_id);

            CREATE TABLE IF NOT EXISTS watchlist_briefing_attempts (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                occurrence_id BIGINT NOT NULL,
                artifact_version INTEGER NOT NULL,
                adapter TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                state TEXT NOT NULL,
                requested_stage TEXT,
                scheduler_task_id TEXT,
                request_id TEXT,
                workflow_run_id TEXT,
                artifact_id TEXT,
                code TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (user_id, occurrence_id, artifact_version, adapter, attempt)
            );
            CREATE INDEX IF NOT EXISTS idx_briefing_attempts_latest
                ON watchlist_briefing_attempts(user_id, occurrence_id, artifact_version, adapter, attempt);

            CREATE TABLE IF NOT EXISTS scrape_run_items (
                run_id BIGINT NOT NULL,
                media_id BIGINT NOT NULL,
                source_id BIGINT,
                UNIQUE (run_id, media_id)
            );

            CREATE TABLE IF NOT EXISTS source_seen_items (
                source_id BIGINT NOT NULL,
                item_key TEXT NOT NULL,
                etag TEXT,
                last_modified TEXT,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                UNIQUE (source_id, item_key)
            );

            CREATE TABLE IF NOT EXISTS scraped_items (
                id BIGSERIAL PRIMARY KEY,
                run_id BIGINT,
                job_id BIGINT,
                source_id BIGINT NOT NULL,
                media_id BIGINT,
                media_uuid TEXT,
                url TEXT,
                title TEXT,
                summary TEXT,
                content TEXT,
                published_at TEXT,
                tags_json TEXT,
                status TEXT NOT NULL,
                reviewed INTEGER NOT NULL DEFAULT 0,
                queued_for_briefing INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_scraped_items_run ON scraped_items(run_id);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_job ON scraped_items(job_id);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_source_url ON scraped_items(source_id, SUBSTR(url, 1, 500));
            CREATE INDEX IF NOT EXISTS idx_scraped_items_status ON scraped_items(status);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_reviewed ON scraped_items(reviewed);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_created ON scraped_items(created_at);

            CREATE TABLE IF NOT EXISTS watchlist_content_alert_rules (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                watchlist_id BIGINT NOT NULL,
                name TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                rule_kind TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'contains',
                pattern TEXT NOT NULL,
                classification TEXT,
                descriptor TEXT,
                entity_type TEXT,
                source_constraints_json TEXT,
                severity TEXT NOT NULL DEFAULT 'medium',
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_content_alert_rules_user_watchlist_enabled
                ON watchlist_content_alert_rules(user_id, watchlist_id, enabled);
            CREATE INDEX IF NOT EXISTS idx_content_alert_rules_user_watchlist_kind
                ON watchlist_content_alert_rules(user_id, watchlist_id, rule_kind);

            CREATE TABLE IF NOT EXISTS watchlist_content_alerts (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                watchlist_id BIGINT NOT NULL,
                rule_id BIGINT NOT NULL,
                item_id BIGINT NOT NULL,
                run_id BIGINT NOT NULL,
                job_id BIGINT NOT NULL,
                source_id BIGINT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'unread',
                title TEXT,
                snippet TEXT,
                matched_text TEXT,
                evidence_json TEXT,
                dedupe_key TEXT NOT NULL,
                created_at TEXT NOT NULL,
                read_at TEXT,
                dismissed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_content_alerts_user_watchlist_status_created
                ON watchlist_content_alerts(user_id, watchlist_id, status, created_at);
            CREATE INDEX IF NOT EXISTS idx_content_alerts_user_watchlist_rule
                ON watchlist_content_alerts(user_id, watchlist_id, rule_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_content_alerts_dedupe_key
                ON watchlist_content_alerts(dedupe_key);

            CREATE TABLE IF NOT EXISTS watchlist_item_saved_views (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                watchlist_id BIGINT NOT NULL,
                name TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                sort TEXT NOT NULL DEFAULT 'created_desc',
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_item_saved_views_user_watchlist
                ON watchlist_item_saved_views(user_id, watchlist_id);

            CREATE TABLE IF NOT EXISTS watchlist_output_presets (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                output_prefs_json TEXT NOT NULL,
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_output_presets_user_updated
                ON watchlist_output_presets(user_id, updated_at DESC);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_output_presets_user_name
                ON watchlist_output_presets(user_id, LOWER(name));

            CREATE TABLE IF NOT EXISTS watchlist_clusters (
                job_id BIGINT NOT NULL,
                cluster_id BIGINT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (job_id, cluster_id)
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_clusters_job ON watchlist_clusters(job_id);
            CREATE INDEX IF NOT EXISTS idx_watchlist_clusters_cluster ON watchlist_clusters(cluster_id);

            CREATE TABLE IF NOT EXISTS watchlist_ia_experiment_events (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                session_id TEXT NOT NULL,
                previous_tab TEXT,
                current_tab TEXT NOT NULL,
                transitions INTEGER NOT NULL DEFAULT 0,
                visited_tabs_json TEXT NOT NULL,
                first_seen_at TEXT,
                last_seen_at TEXT,
                elapsed_ms INTEGER,
                reached_target INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_ia_events_user_variant_created
                ON watchlist_ia_experiment_events(user_id, variant, created_at);
            CREATE INDEX IF NOT EXISTS idx_watchlist_ia_events_user_session_created
                ON watchlist_ia_experiment_events(user_id, session_id, created_at);

            CREATE TABLE IF NOT EXISTS watchlist_onboarding_events (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                event_at TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_onboarding_user_event_created
                ON watchlist_onboarding_events(user_id, event_type, created_at);
            CREATE INDEX IF NOT EXISTS idx_watchlist_onboarding_user_session_eventat
                ON watchlist_onboarding_events(user_id, session_id, event_at);

            CREATE TABLE IF NOT EXISTS feed_websub_subscriptions (
                id BIGSERIAL PRIMARY KEY,
                user_id TEXT NOT NULL,
                source_id BIGINT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                hub_url TEXT NOT NULL,
                topic_url TEXT NOT NULL,
                callback_token TEXT NOT NULL UNIQUE,
                secret TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending',
                lease_seconds INTEGER,
                verified_at TEXT,
                expires_at TEXT,
                last_push_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_websub_source ON feed_websub_subscriptions(source_id);
            CREATE INDEX IF NOT EXISTS idx_websub_state ON feed_websub_subscriptions(state);
            CREATE INDEX IF NOT EXISTS idx_websub_expires ON feed_websub_subscriptions(expires_at);

            CREATE TABLE IF NOT EXISTS deleted_sources (
                user_id TEXT NOT NULL,
                source_id BIGINT NOT NULL,
                payload_json TEXT NOT NULL,
                deleted_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                PRIMARY KEY (user_id, source_id)
            );
            CREATE INDEX IF NOT EXISTS idx_deleted_sources_expires ON deleted_sources(expires_at);

            CREATE TABLE IF NOT EXISTS deleted_jobs (
                user_id TEXT NOT NULL,
                job_id BIGINT NOT NULL,
                payload_json TEXT NOT NULL,
                deleted_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                PRIMARY KEY (user_id, job_id)
            );
            CREATE INDEX IF NOT EXISTS idx_deleted_jobs_expires ON deleted_jobs(expires_at);
            """
        else:
            ddl = """
            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                url TEXT NOT NULL,
                source_type TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                settings_json TEXT,
                last_scraped_at TEXT,
                etag TEXT,
                last_modified TEXT,
                defer_until TEXT,
                status TEXT,
                consec_not_modified INTEGER NOT NULL DEFAULT 0,
                consec_errors INTEGER NOT NULL DEFAULT 0,
                last_success_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sources_user ON sources(user_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_sources_user_url ON sources(user_id, url);

            CREATE TABLE IF NOT EXISTS watchlists (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                objective TEXT,
                domain TEXT NOT NULL DEFAULT 'general',
                status TEXT NOT NULL DEFAULT 'active',
                priority TEXT NOT NULL DEFAULT 'medium',
                tags_json TEXT,
                archived_at TEXT,
                deleted_at TEXT,
                restore_expires_at TEXT,
                paused_job_ids_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_watchlists_user_status ON watchlists(user_id, status);
            CREATE INDEX IF NOT EXISTS idx_watchlists_user_deleted ON watchlists(user_id, deleted_at);

            CREATE TABLE IF NOT EXISTS watchlist_sources (
                watchlist_id INTEGER NOT NULL,
                source_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (watchlist_id, source_id)
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_sources_watchlist ON watchlist_sources(watchlist_id);
            CREATE INDEX IF NOT EXISTS idx_watchlist_sources_source ON watchlist_sources(source_id);

            CREATE TABLE IF NOT EXISTS groups (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                parent_group_id INTEGER
            );
            CREATE UNIQUE INDEX IF NOT EXISTS ux_groups_user_name ON groups(user_id, name);

            CREATE TABLE IF NOT EXISTS source_groups (
                source_id INTEGER NOT NULL,
                group_id INTEGER NOT NULL,
                UNIQUE (source_id, group_id)
            );

            CREATE TABLE IF NOT EXISTS tags (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                UNIQUE (user_id, name)
            );
            CREATE TABLE IF NOT EXISTS source_tags (
                source_id INTEGER NOT NULL,
                tag_id INTEGER NOT NULL,
                UNIQUE (source_id, tag_id)
            );

            CREATE TABLE IF NOT EXISTS scrape_jobs (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                scope_json TEXT,
                schedule_expr TEXT,
                active INTEGER NOT NULL DEFAULT 1,
                max_concurrency INTEGER,
                per_host_delay_ms INTEGER,
                retry_policy_json TEXT,
                output_prefs_json TEXT,
                job_filters_json TEXT,
                schedule_timezone TEXT,
                watchlist_id INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_run_at TEXT,
                next_run_at TEXT,
                wf_schedule_id TEXT,
                collections_feed_binding_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_user ON scrape_jobs(user_id);

            CREATE TABLE IF NOT EXISTS watchlist_schedule_retirements (
                user_id TEXT NOT NULL,
                job_id INTEGER NOT NULL,
                schedule_id TEXT NOT NULL,
                PRIMARY KEY (user_id, job_id, schedule_id)
            );

            CREATE TABLE IF NOT EXISTS scrape_runs (
                id INTEGER PRIMARY KEY,
                job_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT,
                finished_at TEXT,
                stats_json TEXT,
                error_msg TEXT,
                log_path TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_runs_job ON scrape_runs(job_id);

            CREATE TABLE IF NOT EXISTS watchlist_briefing_occurrences (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                job_id INTEGER NOT NULL,
                run_id INTEGER NOT NULL,
                occurrence_key TEXT NOT NULL,
                contract_json TEXT NOT NULL,
                stages_json TEXT NOT NULL,
                artifact_status TEXT NOT NULL,
                delivery_status TEXT NOT NULL,
                output_id INTEGER,
                audio_task_id TEXT,
                delivery_task_id TEXT,
                selected_count INTEGER NOT NULL DEFAULT 0,
                omitted_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (user_id, occurrence_key)
            );
            CREATE INDEX IF NOT EXISTS idx_briefing_occurrences_user_job
                ON watchlist_briefing_occurrences(user_id, job_id);
            CREATE INDEX IF NOT EXISTS idx_briefing_occurrences_run
                ON watchlist_briefing_occurrences(run_id);

            CREATE TABLE IF NOT EXISTS watchlist_briefing_attempts (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                occurrence_id INTEGER NOT NULL,
                artifact_version INTEGER NOT NULL,
                adapter TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                state TEXT NOT NULL,
                requested_stage TEXT,
                scheduler_task_id TEXT,
                request_id TEXT,
                workflow_run_id TEXT,
                artifact_id TEXT,
                code TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE (user_id, occurrence_id, artifact_version, adapter, attempt)
            );
            CREATE INDEX IF NOT EXISTS idx_briefing_attempts_latest
                ON watchlist_briefing_attempts(user_id, occurrence_id, artifact_version, adapter, attempt);

            CREATE TABLE IF NOT EXISTS scrape_run_items (
                run_id INTEGER NOT NULL,
                media_id INTEGER NOT NULL,
                source_id INTEGER,
                UNIQUE (run_id, media_id)
            );

            -- Track per-source seen RSS/Atom items for deduplication
            CREATE TABLE IF NOT EXISTS source_seen_items (
                source_id INTEGER NOT NULL,
                item_key TEXT NOT NULL,
                etag TEXT,
                last_modified TEXT,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                UNIQUE (source_id, item_key)
            );

            CREATE TABLE IF NOT EXISTS scraped_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                job_id INTEGER,
                source_id INTEGER NOT NULL,
                media_id INTEGER,
                media_uuid TEXT,
                url TEXT,
                title TEXT,
                summary TEXT,
                content TEXT,
                published_at TEXT,
                tags_json TEXT,
                status TEXT NOT NULL,
                reviewed INTEGER NOT NULL DEFAULT 0,
                queued_for_briefing INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_scraped_items_run ON scraped_items(run_id);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_job ON scraped_items(job_id);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_source_url ON scraped_items(source_id, SUBSTR(url, 1, 500));
            CREATE INDEX IF NOT EXISTS idx_scraped_items_status ON scraped_items(status);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_reviewed ON scraped_items(reviewed);
            CREATE INDEX IF NOT EXISTS idx_scraped_items_created ON scraped_items(created_at);

            CREATE TABLE IF NOT EXISTS watchlist_content_alert_rules (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                watchlist_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                rule_kind TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'contains',
                pattern TEXT NOT NULL,
                classification TEXT,
                descriptor TEXT,
                entity_type TEXT,
                source_constraints_json TEXT,
                severity TEXT NOT NULL DEFAULT 'medium',
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_content_alert_rules_user_watchlist_enabled
                ON watchlist_content_alert_rules(user_id, watchlist_id, enabled);
            CREATE INDEX IF NOT EXISTS idx_content_alert_rules_user_watchlist_kind
                ON watchlist_content_alert_rules(user_id, watchlist_id, rule_kind);

            CREATE TABLE IF NOT EXISTS watchlist_content_alerts (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                watchlist_id INTEGER NOT NULL,
                rule_id INTEGER NOT NULL,
                item_id INTEGER NOT NULL,
                run_id INTEGER NOT NULL,
                job_id INTEGER NOT NULL,
                source_id INTEGER NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'unread',
                title TEXT,
                snippet TEXT,
                matched_text TEXT,
                evidence_json TEXT,
                dedupe_key TEXT NOT NULL,
                created_at TEXT NOT NULL,
                read_at TEXT,
                dismissed_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_content_alerts_user_watchlist_status_created
                ON watchlist_content_alerts(user_id, watchlist_id, status, created_at);
            CREATE INDEX IF NOT EXISTS idx_content_alerts_user_watchlist_rule
                ON watchlist_content_alerts(user_id, watchlist_id, rule_id);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_content_alerts_dedupe_key
                ON watchlist_content_alerts(dedupe_key);

            CREATE TABLE IF NOT EXISTS watchlist_item_saved_views (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                watchlist_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                filters_json TEXT NOT NULL,
                sort TEXT NOT NULL DEFAULT 'created_desc',
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_item_saved_views_user_watchlist
                ON watchlist_item_saved_views(user_id, watchlist_id);

            CREATE TABLE IF NOT EXISTS watchlist_output_presets (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                output_prefs_json TEXT NOT NULL,
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_output_presets_user_updated
                ON watchlist_output_presets(user_id, updated_at DESC);
            CREATE UNIQUE INDEX IF NOT EXISTS ux_output_presets_user_name
                ON watchlist_output_presets(user_id, LOWER(name));

            CREATE TABLE IF NOT EXISTS watchlist_clusters (
                job_id INTEGER NOT NULL,
                cluster_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (job_id, cluster_id)
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_clusters_job ON watchlist_clusters(job_id);
            CREATE INDEX IF NOT EXISTS idx_watchlist_clusters_cluster ON watchlist_clusters(cluster_id);

            CREATE TABLE IF NOT EXISTS watchlist_ia_experiment_events (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                session_id TEXT NOT NULL,
                previous_tab TEXT,
                current_tab TEXT NOT NULL,
                transitions INTEGER NOT NULL DEFAULT 0,
                visited_tabs_json TEXT NOT NULL,
                first_seen_at TEXT,
                last_seen_at TEXT,
                elapsed_ms INTEGER,
                reached_target INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_ia_events_user_variant_created
                ON watchlist_ia_experiment_events(user_id, variant, created_at);
            CREATE INDEX IF NOT EXISTS idx_watchlist_ia_events_user_session_created
                ON watchlist_ia_experiment_events(user_id, session_id, created_at);

            CREATE TABLE IF NOT EXISTS watchlist_onboarding_events (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL,
                session_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                event_at TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_watchlist_onboarding_user_event_created
                ON watchlist_onboarding_events(user_id, event_type, created_at);
            CREATE INDEX IF NOT EXISTS idx_watchlist_onboarding_user_session_eventat
                ON watchlist_onboarding_events(user_id, session_id, event_at);

            CREATE TABLE IF NOT EXISTS feed_websub_subscriptions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
                hub_url TEXT NOT NULL,
                topic_url TEXT NOT NULL,
                callback_token TEXT NOT NULL UNIQUE,
                secret TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending',
                lease_seconds INTEGER,
                verified_at TEXT,
                expires_at TEXT,
                last_push_at TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_websub_source ON feed_websub_subscriptions(source_id);
            CREATE INDEX IF NOT EXISTS idx_websub_state ON feed_websub_subscriptions(state);
            CREATE INDEX IF NOT EXISTS idx_websub_expires ON feed_websub_subscriptions(expires_at);

            CREATE TABLE IF NOT EXISTS deleted_sources (
                user_id TEXT NOT NULL,
                source_id INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                deleted_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                PRIMARY KEY (user_id, source_id)
            );
            CREATE INDEX IF NOT EXISTS idx_deleted_sources_expires ON deleted_sources(expires_at);

            CREATE TABLE IF NOT EXISTS deleted_jobs (
                user_id TEXT NOT NULL,
                job_id INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                deleted_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                PRIMARY KEY (user_id, job_id)
            );
            CREATE INDEX IF NOT EXISTS idx_deleted_jobs_expires ON deleted_jobs(expires_at);
            """
        backend.create_tables(ddl + _WATCHLIST_RETIREMENT_RLS_DDL if postgres else ddl)
        self._ensure_legacy_columns()

    def _ensure_postgres_feed_predicate_function(self) -> None:
        """Create the permanent PG < 16 JSONB feed-marker helper once at schema init."""
        try:
            with self.backend.transaction() as conn:
                info = getattr(conn, "info", None)
                server_version = getattr(info, "server_version", None)
                if isinstance(server_version, int) and server_version >= 160000:
                    return
                self.backend.execute(
                    """
                    DO $$
                    BEGIN
                        CREATE OR REPLACE FUNCTION watchlists_is_feed(settings TEXT)
                        RETURNS BOOLEAN LANGUAGE plpgsql IMMUTABLE STRICT AS $fn$
                        DECLARE parsed JSONB;
                        BEGIN
                            parsed := settings::jsonb;
                            RETURN parsed ->> 'collections_origin' = 'feed'
                                OR parsed #>> '{collections,origin}' = 'feed';
                        EXCEPTION WHEN data_exception THEN RETURN FALSE;
                        END; $fn$;
                    EXCEPTION WHEN unique_violation THEN
                        NULL;
                    END; $$;
                    """,
                    (),
                    connection=conn,
                )
        except (*_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS, _DatabaseError) as exc:
            logger.warning(
                "Skipping watchlists_is_feed helper creation error_type={}",
                type(exc).__name__,
            )

    def _ensure_legacy_columns(self) -> None:
        # Backfill columns in case tables existed (guarded to avoid noisy duplicate-column errors)
        def _col_exists(table: str, col: str) -> bool:
            try:
                info = self.backend.get_table_info(table)
                names = {str(c.get("name")) for c in info if c.get("name") is not None}
                return col in names
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                return False

        if not _col_exists("scrape_jobs", "wf_schedule_id"):
            with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                self.backend.execute("ALTER TABLE scrape_jobs ADD COLUMN wf_schedule_id TEXT", ())
        if not _col_exists("scrape_jobs", "collections_feed_binding_json"):
            if self.backend.backend_type == BackendType.POSTGRESQL:
                self.backend.execute("ALTER TABLE scrape_jobs ADD COLUMN IF NOT EXISTS collections_feed_binding_json TEXT", ())
            else:
                with self.backend.transaction() as conn:
                    columns = self.backend.get_table_info("scrape_jobs", connection=conn)
                    if not any(column.get("name") == "collections_feed_binding_json" for column in columns):
                        self.backend.execute(
                            "ALTER TABLE scrape_jobs ADD COLUMN collections_feed_binding_json TEXT", (), connection=conn,
                        )
        if self.backend.backend_type == BackendType.POSTGRESQL:
            self._ensure_postgres_feed_predicate_function()
        if not _col_exists("scrape_jobs", "job_filters_json"):
            with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                self.backend.execute("ALTER TABLE scrape_jobs ADD COLUMN job_filters_json TEXT", ())
        if not _col_exists("scrape_jobs", "watchlist_id"):
            watchlist_id_type = "BIGINT" if self.backend.backend_type == BackendType.POSTGRESQL else "INTEGER"
            with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                self.backend.execute(f"ALTER TABLE scrape_jobs ADD COLUMN watchlist_id {watchlist_id_type}", ())  # nosec B608
        with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
            self.backend.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_user_watchlist ON scrape_jobs(user_id, watchlist_id)",
                (),
            )
        for column, ddl in (
            ("defer_until", "TEXT"), ("consec_not_modified", "INTEGER DEFAULT 0"),
            ("consec_errors", "INTEGER DEFAULT 0"), ("last_success_at", "TEXT"),
        ):
            if not _col_exists("sources", column):
                with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                    self.backend.execute(f"ALTER TABLE sources ADD COLUMN {column} {ddl}", ())
        if not _col_exists("scrape_run_items", "source_id"):
            with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                self.backend.execute("ALTER TABLE scrape_run_items ADD COLUMN source_id INTEGER", ())
        if not _col_exists("scraped_items", "content"):
            with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                self.backend.execute("ALTER TABLE scraped_items ADD COLUMN content TEXT", ())
        if not _col_exists("scraped_items", "queued_for_briefing"):
            with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                self.backend.execute(
                    "ALTER TABLE scraped_items ADD COLUMN queued_for_briefing INTEGER NOT NULL DEFAULT 0",
                    (),
                )
        if not _col_exists("watchlists", "paused_job_ids_json"):
            with contextlib.suppress(*_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
                self.backend.execute(
                    "ALTER TABLE watchlists ADD COLUMN paused_job_ids_json TEXT",
                    (),
                )
        self._ensure_preference_default_indexes()
        ensure_watchlist_identities(self.backend)
        # DDL-only adapters expose create_tables but cannot run data migrations.
        if hasattr(self.backend, "transaction"):
            ensure_reader_schema(self.backend)
            ensure_delivery_schema(self.backend)
            ensure_reader_state_schema(self.backend)
            ensure_smart_folder_schema(self.backend)

    def _ensure_preference_default_indexes(self) -> None:
        """Keep the first listed historical default per scope and enforce that choice on future writes."""
        backend = self.backend
        postgres = backend.backend_type == BackendType.POSTGRESQL
        lookup = (
            "SELECT indexname AS name FROM pg_indexes WHERE schemaname = current_schema() AND indexname IN (?, ?)"
            if postgres
            else "SELECT name FROM sqlite_master WHERE type = 'index' AND name IN (?, ?)"
        )
        found = {
            row["name"] for row in backend.execute(lookup, (_SAVED_VIEW_DEFAULT_INDEX, _OUTPUT_PRESET_DEFAULT_INDEX))
        }
        if len(found) == 2:
            return
        with backend.transaction() as conn:
            if postgres:
                backend.execute(
                    "LOCK TABLE watchlist_item_saved_views, watchlist_output_presets IN SHARE ROW EXCLUSIVE MODE",
                    connection=conn,
                )
            for table, scope, index in (
                ("watchlist_item_saved_views", "user_id, watchlist_id", _SAVED_VIEW_DEFAULT_INDEX),
                ("watchlist_output_presets", "user_id", _OUTPUT_PRESET_DEFAULT_INDEX),
            ):
                if index in found:
                    continue
                # Only the fixed identifiers above are interpolated. Repair changes no timestamps.
                backend.execute(
                    f"""
                    UPDATE {table} SET is_default = ? WHERE id IN (
                        SELECT id FROM (
                            SELECT id, ROW_NUMBER() OVER (
                                PARTITION BY {scope} ORDER BY updated_at DESC, id DESC
                            ) AS position FROM {table} WHERE is_default <> 0
                        ) AS ranked WHERE position > 1
                    )
                    """,  # nosec B608
                    (0,),
                    connection=conn,
                )
                backend.execute(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS {index} ON {table} ({scope}) WHERE is_default <> 0",
                    connection=conn,
                )

    def _restore_expires_at(self, undo_window_seconds: int) -> str:
        seconds = max(1, int(undo_window_seconds))
        return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()

    def _is_restore_expired(self, expires_at: str | None) -> bool:
        if not expires_at:
            return True
        try:
            parsed = datetime.fromisoformat(str(expires_at))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc) <= datetime.now(timezone.utc)
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            return True

    def _purge_expired_deleted_records(self) -> None:
        now = _utcnow_iso()
        with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
            self.backend.execute(
                "DELETE FROM deleted_sources WHERE user_id = ? AND expires_at <= ?",
                (self.user_id, now),
            )
        with contextlib.suppress(_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS):
            self.backend.execute(
                "DELETE FROM deleted_jobs WHERE user_id = ? AND expires_at <= ?",
                (self.user_id, now),
            )

    # ------------------------
    # Watchlist containers
    # ------------------------
    def _validate_watchlist_domain(self, domain: str | None) -> str:
        value = (domain or "general").strip().lower()
        if value not in _VALID_WATCHLIST_DOMAINS:
            raise ValueError("invalid_watchlist_domain")
        return value

    def _validate_watchlist_status(self, status: str | None) -> str:
        value = (status or "active").strip().lower()
        if value not in _VALID_WATCHLIST_STATUSES:
            raise ValueError("invalid_watchlist_status")
        return value

    def _validate_watchlist_priority(self, priority: str | None) -> str:
        value = (priority or "medium").strip().lower()
        if value not in _VALID_WATCHLIST_PRIORITIES:
            raise ValueError("invalid_watchlist_priority")
        return value

    def _normalize_watchlist_tags(self, tags: Iterable[str] | None) -> list[str]:
        return dedupe_keywords(tags or [])

    def create_watchlist(
        self,
        *,
        name: str,
        description: str | None = None,
        objective: str | None = None,
        domain: str = "general",
        status: str = "active",
        priority: str = "medium",
        tags: list[str] | None = None,
    ) -> WatchlistRow:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("watchlist_name_required")
        clean_domain = self._validate_watchlist_domain(domain)
        clean_status = self._validate_watchlist_status(status)
        clean_priority = self._validate_watchlist_priority(priority)
        now = _utcnow_iso()
        tags_json = json.dumps(self._normalize_watchlist_tags(tags), ensure_ascii=False)
        archived_at = now if clean_status == "archived" else None
        res = self._execute_insert(
            """
            INSERT INTO watchlists (
                user_id, name, description, objective, domain, status, priority,
                tags_json, archived_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.user_id,
                clean_name,
                description,
                objective,
                clean_domain,
                clean_status,
                clean_priority,
                tags_json,
                archived_at,
                now,
                now,
            ),
        )
        new_id = self._extract_lastrowid(res)
        if not new_id:
            raise RuntimeError("failed_to_create_watchlist")
        return self.get_watchlist(new_id)

    def get_watchlist(
        self, watchlist_id: int, include_deleted: bool = False, *, connection: Any | None = None,
    ) -> WatchlistRow:
        where = "id = ? AND user_id = ?"
        params: list[Any] = [watchlist_id, self.user_id]
        if not include_deleted:
            where += " AND deleted_at IS NULL"
        row = self.backend.execute(
            f"""
            SELECT id, uid, user_id, name, description, objective, domain, status, priority,
                   tags_json, archived_at, deleted_at, restore_expires_at, paused_job_ids_json, created_at, updated_at
            FROM watchlists
            WHERE {where}
            """,  # nosec B608
            tuple(params),
            connection=connection,
        ).first
        if not row:
            raise KeyError("watchlist_not_found")
        return WatchlistRow(**row)

    def find_active_watchlist_by_name(self, name: str) -> WatchlistRow | None:
        """Return the earliest non-deleted watchlist owned by this user matching trimmed ``name``."""
        clean_name = str(name or "").strip()
        if not clean_name:
            return None
        row = self.backend.execute(
            """
            SELECT id, user_id, name, description, objective, domain, status, priority,
                   tags_json, archived_at, deleted_at, restore_expires_at, created_at, updated_at
            FROM watchlists
            WHERE user_id = ? AND deleted_at IS NULL AND name = ?
            ORDER BY id ASC
            LIMIT 1
            """,
            (self.user_id, clean_name),
        ).first
        if not row:
            return None
        return WatchlistRow(**row)

    def list_watchlists(
        self,
        *,
        status: str | None = None,
        include_deleted: bool = False,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[WatchlistRow], int]:
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if not include_deleted:
            where.append("deleted_at IS NULL")
        if status:
            where.append("status = ?")
            params.append(self._validate_watchlist_status(status))
        where_sql = " AND ".join(where)
        total = int(self.backend.execute(f"SELECT COUNT(*) AS cnt FROM watchlists WHERE {where_sql}", tuple(params)).scalar or 0)  # nosec B608
        rows = self.backend.execute(
            f"""
            SELECT id, uid, user_id, name, description, objective, domain, status, priority,
                   tags_json, archived_at, deleted_at, restore_expires_at, created_at, updated_at
            FROM watchlists
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        return [WatchlistRow(**row) for row in rows], total

    def update_watchlist(self, watchlist_id: int, fields: dict[str, Any]) -> WatchlistRow:
        self.get_watchlist(watchlist_id)
        if not fields:
            return self.get_watchlist(watchlist_id)
        sets: list[str] = []
        params: list[Any] = []
        for key in ("name", "description", "objective"):
            if key in fields:
                value = fields.get(key)
                if key == "name":
                    value = str(value or "").strip()
                    if not value:
                        raise ValueError("watchlist_name_required")
                sets.append(f"{key} = ?")
                params.append(value)
        if "domain" in fields:
            sets.append("domain = ?")
            params.append(self._validate_watchlist_domain(fields.get("domain")))
        if "priority" in fields:
            sets.append("priority = ?")
            params.append(self._validate_watchlist_priority(fields.get("priority")))
        if "tags" in fields:
            sets.append("tags_json = ?")
            params.append(json.dumps(self._normalize_watchlist_tags(fields.get("tags")), ensure_ascii=False))
        if "tags_json" in fields:
            sets.append("tags_json = ?")
            params.append(fields.get("tags_json"))
        if "status" in fields:
            status = self._validate_watchlist_status(fields.get("status"))
            sets.append("status = ?")
            params.append(status)
            sets.append("archived_at = ?")
            params.append(_utcnow_iso() if status == "archived" else None)
        if sets:
            sets.append("updated_at = ?")
            params.append(_utcnow_iso())
            params.extend([watchlist_id, self.user_id])
            self.backend.execute(
                f"UPDATE watchlists SET {', '.join(sets)} WHERE id = ? AND user_id = ? AND deleted_at IS NULL",  # nosec B608
                tuple(params),
            )
        return self.get_watchlist(watchlist_id)

    def delete_watchlist(
        self,
        watchlist_id: int,
        *,
        restore_window_seconds: int = 7 * 24 * 60 * 60,
    ) -> tuple[bool, str | None]:
        now = _utcnow_iso()
        expires_at = self._restore_expires_at(restore_window_seconds)
        with self.transaction() as conn:
            try:
                self.get_watchlist(watchlist_id, connection=conn)
            except KeyError:
                return False, None
            active_rows = self.backend.execute(
                """
                SELECT id FROM scrape_jobs
                WHERE watchlist_id = ? AND user_id = ? AND active = 1
                """,
                (watchlist_id, self.user_id),
                connection=conn,
            ).rows
            paused_job_ids = [int(r["id"]) for r in active_rows]
            if paused_job_ids:
                self.backend.execute(
                    """
                    UPDATE scrape_jobs
                    SET active = 0, updated_at = ?
                    WHERE watchlist_id = ? AND user_id = ? AND active = 1
                    """,
                    (now, watchlist_id, self.user_id),
                    connection=conn,
                )
            paused_json = json.dumps(paused_job_ids) if paused_job_ids else None
            result = self.backend.execute(
                """
                UPDATE watchlists
                SET status = 'archived',
                    archived_at = COALESCE(archived_at, ?),
                    deleted_at = ?,
                    restore_expires_at = ?,
                    paused_job_ids_json = ?,
                    updated_at = ?
                WHERE id = ? AND user_id = ? AND deleted_at IS NULL RETURNING uid
                """,
                (now, now, expires_at, paused_json, now, watchlist_id, self.user_id),
                connection=conn,
            )
            if result.scalar:
                invalidate_reader_identity(self, conn, result.scalar)
                refresh_scope(self, conn)
        return bool(result.rowcount > 0), expires_at

    def restore_watchlist(self, watchlist_id: int) -> WatchlistRow:
        now = _utcnow_iso()
        with self.transaction() as conn:
            row = self.get_watchlist(watchlist_id, include_deleted=True, connection=conn)
            if self._is_restore_expired(row.restore_expires_at):
                raise KeyError("watchlist_restore_expired")
            paused_job_ids: list[int] = []
            if row.paused_job_ids_json:
                try:
                    raw_ids = json.loads(row.paused_job_ids_json)
                    if isinstance(raw_ids, list):
                        paused_job_ids = [int(jid) for jid in raw_ids if isinstance(jid, int) or str(jid).isdigit()]
                except (ValueError, TypeError):
                    paused_job_ids = []
            self.backend.execute(
                """
                UPDATE watchlists
                SET deleted_at = NULL,
                    restore_expires_at = NULL,
                    paused_job_ids_json = NULL,
                    updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (now, watchlist_id, self.user_id),
                connection=conn,
            )
            if paused_job_ids:
                placeholders = ",".join("?" for _ in paused_job_ids)
                self.backend.execute(
                    f"""
                    UPDATE scrape_jobs
                    SET active = 1, updated_at = ?
                    WHERE user_id = ? AND watchlist_id = ? AND id IN ({placeholders})
                    """,  # nosec B608
                    (now, self.user_id, watchlist_id, *paused_job_ids),
                    connection=conn,
                )
            refresh_scope(self, conn)
            return self.get_watchlist(watchlist_id, connection=conn)

    def _lock_source_relation(
        self, connection: Any, source_id: int, source_uid: str, watchlist: WatchlistRow | None = None
    ) -> int:
        """Serialize relationship edits and reject any identity replaced since lookup."""
        seq = next_reader_sequence(self, connection, require_ready=False)
        if not self.backend.execute(
            "SELECT 1 FROM sources WHERE user_id = ? AND id = ? AND uid = ?",
            (self.user_id, source_id, source_uid),
            connection=connection,
        ).scalar:
            raise KeyError("source_not_found")
        if (
            watchlist is not None
            and not self.backend.execute(
                "SELECT 1 FROM watchlists WHERE user_id = ? AND id = ? AND uid = ? AND deleted_at IS NULL",
                (self.user_id, watchlist.id, watchlist.uid),
                connection=connection,
            ).scalar
        ):
            raise KeyError("watchlist_not_found")
        return seq

    def add_source_to_watchlist(
        self, watchlist_id: int, source_id: int, *, expected_source_uid: str | None = None,
        expected_source: SourceRow | None = None,
    ) -> bool:
        """Pin both identities across the lookup and the eventual relationship write."""
        watchlist = self.get_watchlist(watchlist_id)
        source_uid = expected_source_uid if expected_source_uid is not None else self.get_source(source_id).uid
        with self.transaction() as conn:
            if expected_source is not None:
                current = self.get_source(source_id, connection=conn)
                if (current.uid, current.url, current.source_type) != (
                    expected_source.uid, expected_source.url, expected_source.source_type
                ):
                    raise WatchlistSourceConflictError("The source URL or type changed. Reload the source and try again.")
                source_uid = expected_source.uid
            seq = self._lock_source_relation(conn, source_id, source_uid, watchlist)
            result = self.backend.execute(
                """
                INSERT INTO watchlist_sources (watchlist_id, source_id, created_at, watchlist_uid, source_uid)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(watchlist_id, source_id) DO UPDATE SET
                    watchlist_uid = excluded.watchlist_uid, source_uid = excluded.source_uid
                WHERE watchlist_sources.watchlist_uid IS NULL OR watchlist_sources.source_uid IS NULL
                """,
                (watchlist.id, source_id, _utcnow_iso(), watchlist.uid, source_uid),
                connection=conn,
            )
            refresh_scope(self, conn, source_uid=source_uid, seq=seq)
            return bool(result.rowcount)

    def detach_source_from_watchlist(self, watchlist_id: int, source_id: int) -> None:
        """Remove just this verified path and immediately fence any complete departures."""
        watchlist = self.get_watchlist(watchlist_id)
        source = self.get_source(source_id)
        with self.transaction() as conn:
            seq = self._lock_source_relation(conn, source.id, source.uid, watchlist)
            self.backend.execute(
                """DELETE FROM watchlist_sources WHERE watchlist_id = ? AND watchlist_uid = ?
                   AND source_id = ? AND source_uid = ?""",
                (watchlist.id, watchlist.uid, source.id, source.uid),
                connection=conn,
            )
            refresh_scope(self, conn, source_uid=source.uid, seq=seq)

    remove_source_from_watchlist = detach_source_from_watchlist

    def list_watchlist_sources(
        self,
        watchlist_id: int,
        *,
        limit: int,
        offset: int,
    ) -> tuple[list[SourceRow], int]:
        self.get_watchlist(watchlist_id)
        total = int(
            self.backend.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM sources s
                JOIN reader_watchlist_sources ws ON ws.source_id = s.id
                WHERE s.user_id = ? AND ws.watchlist_id = ?
                """,
                (self.user_id, watchlist_id),
            ).scalar
            or 0
        )
        rows = self.backend.execute(
            """
            SELECT s.id, s.uid, s.user_id, s.name, s.url, s.source_type, s.active,
                   s.settings_json, s.last_scraped_at, s.etag, s.last_modified,
                   s.defer_until, s.status, s.consec_not_modified, s.consec_errors, s.last_success_at,
                   s.created_at, s.updated_at
            FROM sources s
            JOIN reader_watchlist_sources ws ON ws.source_id = s.id
            WHERE s.user_id = ? AND ws.watchlist_id = ?
            ORDER BY s.created_at DESC, s.id DESC
            LIMIT ? OFFSET ?
            """,
            (self.user_id, watchlist_id, limit, offset),
        ).rows
        out: list[SourceRow] = []
        tags_map = self._fetch_tags_for_source_ids([int(row.get("id")) for row in rows])
        for row in rows:
            sid = int(row.get("id"))
            out.append(SourceRow(tags=tags_map.get(sid, []), **row))
        return out, total

    def get_watchlist_summaries(self, watchlist_ids: list[int]) -> dict[int, dict[str, Any]]:
        """Unread items, feed and monitor health and next run for each Watchlist."""
        ids = [int(watchlist_id) for watchlist_id in watchlist_ids]
        summaries: dict[int, dict[str, Any]] = {
            watchlist_id: {
                "unread": 0,
                "feeds": 0,
                "feed_problems": 0,
                "monitors": 0,
                "failing_monitors": 0,
                "next_run_at": None,
            }
            for watchlist_id in ids
        }
        if not ids:
            return summaries
        placeholders = ",".join("?" for _ in ids)
        params = (self.user_id, *ids)
        for sql in (
            """
            SELECT target.id AS watchlist_id, COUNT(*) AS unread
            FROM watchlists target JOIN reader_items si ON si.owner_id = target.user_id
            WHERE target.user_id = ? AND target.id IN ({placeholders}) AND NOT si.is_read
              AND {eligible} AND {scope}
            GROUP BY target.id
            """,
            # Paused feeds are inactive but still need the user; other inactive feeds do not.
            """
            SELECT ws.watchlist_id, COUNT(*) AS feeds,
                   SUM(CASE WHEN SUBSTR(s.status, 1, 6) = 'paused'
                             OR (s.active = 1 AND (SUBSTR(s.status, 1, 5) = 'error'
                                                   OR SUBSTR(s.status, 1, 7) = 'partial'))
                            THEN 1 ELSE 0 END) AS feed_problems
            FROM reader_watchlist_sources ws JOIN sources s ON s.id = ws.source_id
            WHERE s.user_id = ? AND ws.watchlist_id IN ({placeholders})
            GROUP BY ws.watchlist_id
            """,
            """
            SELECT sj.watchlist_id, COUNT(*) AS monitors,
                   SUM(CASE WHEN sj.active = 1 AND LOWER(COALESCE(r.status, '')) IN ('failed', 'partial') THEN 1 ELSE 0 END) AS failing_monitors,
                   MIN(CASE WHEN sj.active = 1 THEN sj.next_run_at END) AS next_run_at
            FROM scrape_jobs sj
            LEFT JOIN scrape_runs r ON r.id = (SELECT MAX(latest.id) FROM scrape_runs latest WHERE latest.job_id = sj.id)
            WHERE sj.user_id = ? AND sj.watchlist_id IN ({placeholders})
            GROUP BY sj.watchlist_id
            """,
        ):
            query = sql.format(
                placeholders=placeholders, eligible=_READER_ELIGIBLE,
                scope=self._watchlist_item_scope().replace("?", "target.id"),
            )
            for row in self.backend.execute(query, params).rows:
                values = dict(row)
                summaries[int(values.pop("watchlist_id"))].update(
                    {key: value if key == "next_run_at" else int(value or 0) for key, value in values.items()}
                )
        return summaries

    def list_source_watchlist_ids(self, source_id: int, *, include_deleted: bool = False) -> list[int]:
        self.get_source(source_id)
        where = ["ws.source_id = ?", "w.user_id = ?"]
        params: list[Any] = [source_id, self.user_id]
        if not include_deleted:
            where.append("w.deleted_at IS NULL")
        rows = self.backend.execute(
            f"""
            SELECT ws.watchlist_id
            FROM reader_watchlist_sources ws
            JOIN watchlists w ON w.id = ws.watchlist_id
            WHERE {' AND '.join(where)}
            ORDER BY ws.created_at ASC, ws.watchlist_id ASC
            """,  # nosec B608
            tuple(params),
        ).rows
        out: list[int] = []
        for row in rows:
            value = row.get("watchlist_id")
            if value is not None:
                out.append(int(value))
        return out

    def ensure_default_watchlist(self) -> WatchlistRow:
        """Resolve the per-owner import destination even after it has been renamed."""
        current_sql = (
            "SELECT w.id FROM watchlist_defaults d JOIN watchlists w ON w.id=d.watchlist_id AND w.user_id=d.user_id "
            "WHERE d.user_id=? AND w.deleted_at IS NULL"
        )
        current = self.backend.execute(current_sql, (self.user_id,)).scalar
        if current is not None:
            return self.get_watchlist(int(current))
        description = "Migrated unscoped Watchlists content."
        objective = "Hold sources and monitors created before first-class Watchlists."
        with self.transaction() as conn:
            self.backend.execute(
                "INSERT INTO watchlist_defaults(user_id) VALUES (?) ON CONFLICT(user_id) DO NOTHING",
                (self.user_id,), connection=conn,
            )
            lock = " FOR UPDATE" if self.backend.backend_type == BackendType.POSTGRESQL else ""
            previous = self.backend.execute(
                "SELECT watchlist_id FROM watchlist_defaults WHERE user_id=?" + lock,  # nosec B608 - static lock clause
                (self.user_id,), connection=conn,
            ).scalar
            current = self.backend.execute(current_sql, (self.user_id,), connection=conn).scalar
            if current is None and previous is None:
                # Older versions could rename the generated default before recording its ID.
                current = self.backend.execute(
                    "SELECT id FROM watchlists WHERE user_id=? AND deleted_at IS NULL "
                    "AND ((description=? AND objective=?) OR name=?) "
                    "ORDER BY CASE WHEN description=? AND objective=? THEN 0 ELSE 1 END, id LIMIT 1",
                    (self.user_id, description, objective, _DEFAULT_WATCHLIST_NAME, description, objective),
                    connection=conn,
                ).scalar
            if current is None:
                now = _utcnow_iso()
                current = self._extract_lastrowid(self._execute_insert(
                    "INSERT INTO watchlists(user_id, name, description, objective, tags_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, '[]', ?, ?)",
                    (self.user_id, _DEFAULT_WATCHLIST_NAME, description, objective, now, now), connection=conn,
                ))
            if current is None:
                raise RuntimeError("failed_to_create_default_watchlist")
            if current != previous:
                self.backend.execute(
                    "UPDATE watchlist_defaults SET watchlist_id=? WHERE user_id=?",
                    (current, self.user_id), connection=conn,
                )
        self.backfill_default_watchlist_scope(int(current))
        return self.get_watchlist(int(current))

    def ensure_default_watchlist_for_unscoped_content(self) -> WatchlistRow | None:
        """Give sources and monitors that belong to no Watchlist a home; do nothing when there are none.

        Creating the default unconditionally would bring it back after a rename or delete.
        """
        has_unscoped = self.backend.execute(
            f"""
            SELECT 1 FROM sources WHERE {_UNSCOPED_SOURCE_SQL}
            UNION ALL
            SELECT 1 FROM scrape_jobs WHERE user_id = ? AND watchlist_id IS NULL
            LIMIT 1
            """,  # nosec B608 - constant SQL fragment
            (self.user_id, self.user_id),
        ).first
        if not has_unscoped:
            return None
        watchlist = self.ensure_default_watchlist()
        self.backfill_default_watchlist_scope(int(watchlist.id))
        return watchlist

    def backfill_default_watchlist_scope(self, watchlist_id: int | None = None) -> None:
        target = int(watchlist_id or self.ensure_default_watchlist().id)
        watchlist = self.get_watchlist(target)
        now = _utcnow_iso()
        try:
            with self.transaction() as conn:
                seq = next_reader_sequence(self, conn, require_ready=False)
                added = self.backend.execute(
                    f"""
                    INSERT INTO watchlist_sources (watchlist_id, source_id, created_at, watchlist_uid, source_uid)
                    SELECT ?, id, ?, ?, uid
                    FROM sources
                    WHERE {_UNSCOPED_SOURCE_SQL}
                    ON CONFLICT(watchlist_id, source_id) DO NOTHING
                    """,  # nosec B608 -- fixed unscoped predicate
                    (target, now, watchlist.uid, self.user_id),
                    connection=conn,
                )
                if added.rowcount:
                    refresh_scope(self, conn, seq=seq)
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            source_rows = self.backend.execute(
                f"SELECT id FROM sources WHERE {_UNSCOPED_SOURCE_SQL}",  # nosec B608 - constant SQL fragment
                (self.user_id,),
            ).rows
            for source_row in source_rows:
                source_id = source_row.get("id")
                if source_id is None:
                    continue
                self.add_source_to_watchlist(target, int(source_id))
        self.backend.execute(
            """
            UPDATE scrape_jobs
            SET watchlist_id = ?, watchlist_uid = ?
            WHERE user_id = ? AND watchlist_id IS NULL
            """,
            (target, watchlist.uid, self.user_id),
        )

    def _ensure_tag_ids_with_connection(self, names: list[str], connection: Any) -> list[int]:
        return ensure_owner_tag_ids(self.backend, WATCHLIST_TAGS, self.user_id, names, connection=connection)

    def ensure_tag_ids(self, names: list[str]) -> list[int]:
        """Return this owner's tag ids for ``names``, matched by identity; new tags keep their casing."""
        return ensure_owner_tag_ids(self.backend, WATCHLIST_TAGS, self.user_id, names)
    def list_tags(self, q: str | None, limit: int, offset: int) -> tuple[list[TagRow], int]:
        """List this owner's tags by identity; ``q`` matches an identity substring ("ss" finds "Straße").

        ``%`` and ``_`` in ``q`` are literal characters (not LIKE wildcards), and tags are ordered
        by identity code point, then id.
        """
        rows = tags_containing(self.backend, WATCHLIST_TAGS, self.user_id, q or "")
        return [TagRow(**row) for row in rows[offset : offset + limit]], len(rows)

    # ------------------------
    # Sources
    # ------------------------
    def _ensure_source_owner(self, source_id: int, *, connection: Any | None = None) -> int:
        source_id = int(source_id)
        self.get_source(source_id, connection=connection)
        return source_id

    def _validate_group_ids_for_user(self, group_ids: Iterable[int] | None) -> dict[int, str]:
        """Keep the validated group identities in request order for the later write."""
        clean_ids: list[int] = []
        seen: set[int] = set()
        for gid in group_ids or []:
            try:
                val = int(gid)
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                continue
            if val <= 0 or val in seen:
                continue
            seen.add(val)
            clean_ids.append(val)
        if not clean_ids:
            return {}

        placeholders = ",".join(["?"] * len(clean_ids))
        # B608 rationale: only placeholder tokens are generated; values are parameter-bound.
        rows = self.backend.execute(
            f"SELECT id, uid FROM groups WHERE user_id = ? AND id IN ({placeholders})",  # nosec B608
            (self.user_id, *clean_ids),
        ).rows
        identities = {int(row["id"]): row["uid"] for row in rows}
        if identities.keys() != seen:
            raise ValueError("group_not_found")
        return {gid: identities[gid] for gid in clean_ids}

    def create_source(
        self,
        *,
        name: str,
        url: str,
        source_type: str,
        active: bool = True,
        settings_json: str | None = None,
        tags: list[str] | None = None,
        group_ids: list[int] | None = None,
        watchlist_id: int | None = None,
    ) -> SourceRow:
        now = _utcnow_iso()
        groups = self._validate_group_ids_for_user(group_ids)
        target = int(watchlist_id) if watchlist_id is not None else int(self.ensure_default_watchlist().id)
        watchlist = self.get_watchlist(target)
        # Publish the row and its intended membership together; a concurrent legacy
        # backfill must never see a new explicitly scoped source without its link.
        with self.transaction() as conn:
            seq = next_reader_sequence(self, conn, require_ready=False)
            id_sql = next_watchlist_id_sql(self.backend, "source")
            inserted = self.backend.execute(
                "INSERT INTO sources (id, user_id, name, url, source_type, active, settings_json, created_at, updated_at) "
                f"VALUES ({id_sql}, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(user_id, url) DO NOTHING RETURNING id",  # nosec B608
                (self.user_id, name, url, source_type, int(active), settings_json, now, now), connection=conn,
            ).first
            created_new = inserted is not None
            if inserted is None:
                # Keep a concurrent edit from changing the URL or type before attachment.
                lookup = "SELECT id, source_type FROM sources WHERE user_id=? AND url=?"
                if self.backend.backend_type == BackendType.POSTGRESQL:
                    lookup += " FOR UPDATE"
                inserted = self.backend.execute(lookup, (self.user_id, url), connection=conn).first
                if inserted and inserted["source_type"] != source_type:
                    raise WatchlistSourceConflictError()
            if not inserted:
                raise RuntimeError("failed_to_create_or_lookup_source")
            sid = int(inserted["id"])
            source_uid = self.backend.execute(
                "SELECT uid FROM sources WHERE id=? AND user_id=?", (sid, self.user_id), connection=conn
            ).scalar
            membership = self.backend.execute(
                """INSERT INTO watchlist_sources(watchlist_id,source_id,created_at,watchlist_uid,source_uid)
                   VALUES (?,?,?,?,?) ON CONFLICT(watchlist_id,source_id) DO UPDATE SET
                   watchlist_uid=excluded.watchlist_uid,source_uid=excluded.source_uid
                   WHERE watchlist_sources.watchlist_uid IS NULL OR watchlist_sources.source_uid IS NULL""",
                (target, sid, now, watchlist.uid, source_uid), connection=conn,
            )
            if created_new or membership.rowcount:
                refresh_scope(self, conn, source_uid=source_uid, seq=seq)
        if tags:
            tag_ids = self.ensure_tag_ids(tags)
            for tid in tag_ids:
                try:
                    self.backend.execute(
                        "INSERT INTO source_tags (source_id, tag_id) VALUES (?, ?) ON CONFLICT(source_id, tag_id) DO NOTHING",
                        (sid, tid),
                    )
                except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                    # Fallback for engines without ON CONFLICT (should rarely trigger)
                    self.backend.execute(
                        "INSERT INTO source_tags (source_id, tag_id) SELECT ?, ? WHERE NOT EXISTS (SELECT 1 FROM source_tags WHERE source_id = ? AND tag_id = ?)",
                        (sid, tid, sid, tid),
                    )
        if groups:
            self._write_source_groups(sid, source_uid, groups, replace=False)
        row = self.get_source(sid)
        row.was_created = created_new
        row.was_attached = membership.rowcount > 0
        return row

    def create_collection_feed_source(
        self,
        *,
        name: str,
        url: str,
        source_type: str,
        active: bool,
        tags: list[str],
        watchlist_id: int,
        connection: Any,
    ) -> SourceRow:
        """Reserve a URL inside the feed transaction without modifying an existing source."""
        watchlist = self.get_watchlist(watchlist_id, connection=connection)
        seq = next_reader_sequence(self, connection, require_ready=False)
        now = _utcnow_iso()
        id_sql = next_watchlist_id_sql(self.backend, "source")
        lock_clause = " FOR SHARE" if self.backend.backend_type == BackendType.POSTGRESQL else ""
        for attempt in range(2):
            result = self._execute_insert(
                f"""
                INSERT INTO sources (id, user_id, name, url, source_type, active, created_at, updated_at)
                VALUES ({id_sql}, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(user_id, url) DO NOTHING
                """,  # nosec B608 - id_sql contains only fixed backend allocation expressions
                (self.user_id, name, url, source_type, int(active), now, now),
                connection=connection,
            )
            if result.rowcount:
                break
            row = self.backend.execute(
                f"""
                SELECT id, uid, user_id, name, url, source_type, active, settings_json, last_scraped_at, etag,
                       last_modified, defer_until, status, consec_not_modified, consec_errors, last_success_at,
                       created_at, updated_at
                FROM sources WHERE user_id = ? AND url = ?{lock_clause}
                """,  # nosec B608 - fixed lock clause
                (self.user_id, url),
                connection=connection,
            ).first
            if row:
                tags_map = self._fetch_tags_for_source_ids([int(row["id"])], connection=connection)
                existing = SourceRow(**row, tags=tags_map.get(int(row["id"]), []))
                if existing.source_type != source_type:
                    raise WatchlistSourceConflictError()
                return existing
            if attempt == 1:
                raise RuntimeError("feed_source_disappeared")

        source_id = self._extract_lastrowid(result)
        if not source_id:
            raise RuntimeError("failed_to_create_feed_source")
        source = self.get_source(source_id, connection=connection)
        self.backend.execute(
            """INSERT INTO watchlist_sources (watchlist_id, source_id, created_at, watchlist_uid, source_uid)
               VALUES (?, ?, ?, ?, ?)""",
            (watchlist_id, source_id, now, watchlist.uid, source.uid),
            connection=connection,
        )
        for tag_id in self._ensure_tag_ids_with_connection(tags, connection):
            self.backend.execute(
                "INSERT INTO source_tags (source_id, tag_id) VALUES (?, ?)",
                (source_id, tag_id),
                connection=connection,
            )
        source = self.get_source(source_id, connection=connection)
        refresh_scope(self, connection, source_uid=source.uid, seq=seq)
        source.was_created = True
        source.was_attached = True
        return source

    def get_source_by_url(self, url: str) -> SourceRow | None:
        row = self.backend.execute(
            """
            SELECT id, uid, user_id, name, url, source_type, active, settings_json,
                   last_scraped_at, etag, last_modified, status,
                   created_at, updated_at, defer_until, consec_not_modified, consec_errors, last_success_at
            FROM sources
            WHERE user_id = ? AND url = ?
            """,
            (self.user_id, url),
        ).first
        if not row:
            return None
        sid = int(row.get("id"))
        trows = self.backend.execute(
            "SELECT t.name FROM source_tags st JOIN tags t ON st.tag_id = t.id WHERE st.source_id = ?",
            (sid,),
        ).rows
        tags = [r["name"] for r in trows if r.get("name")]
        return SourceRow(tags=tags, **row)

    def _fetch_tags_for_source_ids(
        self, source_ids: Iterable[int], *, connection: Any | None = None,
    ) -> dict[int, list[str]]:
        """Batch-fetch tag names for many sources: ``{source_id: [tag_name, ...]}``.

        Replaces the per-source ``source_tags`` JOIN loop used to enrich
        source listings, so a page of N sources issues one JOIN query (per
        900-ID chunk) instead of N. Tags are returned in tag ID order for
        deterministic output; IDs without tags map to an empty list.
        """
        clean_ids: list[int] = []
        seen: set[int] = set()
        for raw in source_ids or []:
            if raw is None:
                continue
            try:
                sid = int(raw)
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                continue
            if sid in seen:
                continue
            seen.add(sid)
            clean_ids.append(sid)
        if not clean_ids:
            return {}
        mapping: dict[int, list[str]] = {sid: [] for sid in clean_ids}
        for start in range(0, len(clean_ids), _SOURCE_TAG_BATCH_CHUNK):
            chunk = clean_ids[start : start + _SOURCE_TAG_BATCH_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            # B608 rationale: only placeholder tokens are generated; values are parameter-bound.
            rows = self.backend.execute(
                f"""
                SELECT st.source_id AS source_id, t.name AS name
                FROM source_tags st
                JOIN tags t ON st.tag_id = t.id
                WHERE t.user_id = ? AND st.source_id IN ({placeholders})
                ORDER BY st.source_id, st.tag_id
                """,  # nosec B608
                (self.user_id, *chunk),
                connection=connection,
            ).rows
            for row in rows:
                sid = int(row.get("source_id"))
                name = row.get("name")
                if name:
                    mapping.setdefault(sid, []).append(str(name))
        return mapping

    def get_source(self, source_id: int, *, connection: Any | None = None) -> SourceRow:
        row = self.backend.execute(
            "SELECT id, uid, user_id, name, url, source_type, active, settings_json, last_scraped_at, etag, last_modified, defer_until, status, consec_not_modified, consec_errors, last_success_at, created_at, updated_at FROM sources WHERE id = ? AND user_id = ?",
            (source_id, self.user_id),
            connection=connection,
        ).first
        if not row:
            raise KeyError("source_not_found")
        sid = int(row["id"])
        tags = self._fetch_tags_for_source_ids([sid], connection=connection)[sid]
        return SourceRow(tags=tags, **row)

    def get_sources_by_ids(self, source_ids: Iterable[int]) -> dict[int, SourceRow]:
        """Batch-fetch sources by ID: ``{source_id: SourceRow}``.

        Equivalent to calling ``get_source`` per ID (same columns, same tag
        ordering) but with one sources SELECT plus one batched tags SELECT per
        900-ID chunk. Missing or non-owned IDs are absent from the result.
        """
        clean_ids: list[int] = []
        seen: set[int] = set()
        for raw in source_ids or []:
            if raw is None:
                continue
            try:
                sid = int(raw)
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                continue
            if sid in seen:
                continue
            seen.add(sid)
            clean_ids.append(sid)
        if not clean_ids:
            return {}
        rows_by_id: dict[int, Any] = {}
        for start in range(0, len(clean_ids), _SOURCE_TAG_BATCH_CHUNK):
            chunk = clean_ids[start : start + _SOURCE_TAG_BATCH_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            # B608 rationale: only placeholder tokens are generated; values are parameter-bound.
            rows = self.backend.execute(
                f"""
                SELECT id, uid, user_id, name, url, source_type, active, settings_json,
                       last_scraped_at, etag, last_modified, defer_until, status,
                       consec_not_modified, consec_errors, last_success_at, created_at, updated_at
                FROM sources
                WHERE user_id = ? AND id IN ({placeholders})
                """,  # nosec B608
                (self.user_id, *chunk),
            ).rows
            for row in rows:
                if row.get("id") is not None:
                    rows_by_id[int(row.get("id"))] = row
        if not rows_by_id:
            return {}
        tags_map = self._fetch_tags_for_source_ids(list(rows_by_id))
        return {
            sid: SourceRow(tags=tags_map.get(sid, []), **row)
            for sid, row in rows_by_id.items()
        }

    def sources_for_run(
        self,
        source_ids: list[int],
        tag_names: list[str],
        group_ids: list[int],
        *,
        include_paused: bool = False,
    ) -> list[SourceRow]:
        """Select the ordered union once, then hydrate tags in bounded batches."""
        tags = dedupe_keywords(tag_names)
        if not (source_ids or tags or group_ids):
            return []
        # Bind each ID list once, independently of the driver's parameter limit.
        values = (
            "jsonb_array_elements_text(CAST(? AS jsonb)) AS ids(value)"
            if self.backend.backend_type == BackendType.POSTGRESQL
            else "json_each(?)"
        )
        branches = []
        params: list[Any] = []
        if source_ids:
            branches.append(" ".join(("SELECT CAST(value AS BIGINT) AS id, 0 AS priority FROM", values)))
            params.append(json.dumps(source_ids))
        if tags:
            where, tag_params = self._source_selection(None, tags, None)
            branches.append(" ".join(("SELECT id, 1 AS priority FROM sources WHERE", where)))
            params.extend(tag_params)
        if group_ids:
            branches.append(
                " ".join(
                    (
                        "SELECT sg.source_id AS id, 2 AS priority FROM reader_source_groups sg",
                        "JOIN groups g ON g.id = sg.group_id WHERE g.user_id = ?",
                        "AND g.id IN (SELECT CAST(value AS BIGINT) FROM",
                        values,
                        ")",
                    )
                )
            )
            params.extend((self.user_id, json.dumps(group_ids)))
        # ADR-116 requires paused sources in run statistics, never in fetches.
        active = (
            "(s.active = 1 OR (s.active = 0 AND substr(s.status, 1, 6) = 'paused'))"
            if include_paused
            else "s.active = 1"
        )
        query = " ".join(
            (
                "WITH matches AS (",
                " UNION ALL ".join(branches),
                "),",
                "selected AS (SELECT id, MIN(priority) AS priority FROM matches GROUP BY id)",
                "SELECT s.id, s.uid, s.user_id, s.name, s.url, s.source_type, s.active, s.settings_json,",
                "s.last_scraped_at, s.etag, s.last_modified, s.defer_until, s.status,",
                "s.consec_not_modified, s.consec_errors, s.last_success_at, s.created_at, s.updated_at",
                "FROM selected JOIN sources s ON s.id = selected.id WHERE s.user_id = ? AND",
                active,
                "ORDER BY selected.priority, s.created_at DESC, s.id DESC",
            )
        )
        rows = self.backend.execute(query, (*params, self.user_id)).rows
        tags_by_id = self._fetch_tags_for_source_ids(row["id"] for row in rows)
        selected = {row["id"]: SourceRow(tags=tags_by_id.get(row["id"], []), **row) for row in rows}
        # Explicit sources follow caller order, then tags and groups are newest first.
        ordered = dict.fromkeys([*source_ids, *selected])
        return [selected[sid] for sid in ordered if sid in selected]

    def iter_opml_sources(
        self,
        tag_names: list[str] | None,
        group_ids: list[int] | None,
        *,
        watchlist_id: int | None = None,
    ) -> Generator[dict[str, str], None, None]:
        """Read only the feed projection from one ordered statement, in bounded blocks."""
        with self._operation_backend_pin() as backend, backend.get_pool().connection() as conn:
            where, params = self._source_selection(
                None,
                tag_names,
                group_ids,
                watchlist_id=watchlist_id,
                connection=conn,
            )
            if group_ids:
                where += " AND active = 1"
            sql, bindings = prepare_backend_statement(
                backend.backend_type,
                f"SELECT name, url FROM sources WHERE {where} AND LOWER(source_type) = 'rss' "
                "ORDER BY created_at DESC, id DESC",  # nosec B608
                tuple(params),
            )
            # A regular psycopg cursor buffers the full result in the client.
            cursor = conn.cursor(name="watchlists_opml") if backend.backend_type == BackendType.POSTGRESQL else conn.cursor()
            try:
                cursor.execute(sql, bindings)
                while rows := cursor.fetchmany(256):
                    yield from (dict(row) for row in rows)
            finally:
                cursor.close()

    def _source_selection(
        self,
        q: str | None,
        tag_names: list[str] | None,
        group_ids: list[int] | None,
        watchlist_id: int | None = None,
        *,
        source_type: str | None = None,
        health_status: str | None = None,
        connection: Any | None = None,
    ) -> tuple[str, list[Any]]:
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if q:
            where.append("(name LIKE ? OR url LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like])
        if source_type is not None:
            normalized_types = list(
                dict.fromkeys(
                    part.strip().lower()
                    for part in str(source_type).split(",")
                    if part.strip()
                )
            )
            if len(normalized_types) == 1:
                where.append("LOWER(source_type) = ?")
                params.append(normalized_types[0])
            elif normalized_types:
                marks = ",".join("?" for _ in normalized_types)
                where.append(f"LOWER(source_type) IN ({marks})")  # nosec B608
                params.extend(normalized_types)
        # Group filter: OR semantics (source belongs to any of the given groups)
        if group_ids:
            placeholders = ",".join(["?"] * len(group_ids))
            where.append(
                f"EXISTS (SELECT 1 FROM reader_source_groups sg WHERE sg.source_id = sources.id AND sg.group_id IN ({placeholders}))"  # nosec B608
            )
            params.extend(group_ids)
        if watchlist_id is not None:
            where.append(
                "EXISTS (SELECT 1 FROM reader_watchlist_sources ws WHERE ws.source_id = sources.id AND ws.watchlist_id = ?)"
            )
            params.append(int(watchlist_id))
        # Tag filter: require all tags
        wanted_tags = dedupe_keywords(tag_names or [])
        if wanted_tags:
            tag_map = match_tag_ids(self.backend, WATCHLIST_TAGS, self.user_id, wanted_tags, all_matches=True, connection=connection)
            if len(tag_map) < len(wanted_tags):
                return "1 = 0", []
            for ids in tag_map.values():
                marks = ", ".join("?" for _ in ids)
                where.append(f"EXISTS (SELECT 1 FROM source_tags st WHERE st.source_id = sources.id AND st.tag_id IN ({marks}))")  # nosec B608
                params.extend(ids)
        if health_status:
            normalized_health = str(health_status).strip().lower()
            error_predicate = (
                "(COALESCE(consec_errors, 0) > 0 "
                "OR LOWER(COALESCE(status, '')) LIKE 'error%' "
                "OR LOWER(COALESCE(status, '')) LIKE 'partial:%' "
                "OR LOWER(COALESCE(status, '')) IN ('deferred', 'forum_disabled'))"
            )
            if normalized_health == "paused":
                where.append("active = 0 AND LOWER(COALESCE(status, '')) LIKE 'paused%'")
            elif normalized_health == "inactive":
                where.append("active = 0 AND LOWER(COALESCE(status, '')) NOT LIKE 'paused%'")
            elif normalized_health == "error":
                where.append(f"active = 1 AND {error_predicate}")
            elif normalized_health == "healthy":
                where.append(f"active = 1 AND NOT {error_predicate}")
        return " AND ".join(where), params

    def list_collection_feeds(self, *, q: str | None, limit: int, offset: int) -> tuple[list[SourceRow], int]:
        """Count and page the owner's top-level and legacy nested feed markers."""
        where, params = self._source_selection(q, None, None)
        if self.backend.backend_type == BackendType.POSTGRESQL:
            with self.transaction() as conn:
                if conn.info.server_version >= 160000:
                    marker = """CASE WHEN pg_input_is_valid(settings_json, 'jsonb') THEN
                        (settings_json::jsonb ->> 'collections_origin' = 'feed'
                         OR settings_json::jsonb #>> '{collections,origin}' = 'feed') END"""
                else:
                    # Created once during PG schema init; no DDL on read path.
                    marker = "watchlists_is_feed(settings_json)"
                return self._source_page(f"{where} AND {marker}", params, limit, offset, connection=conn)
        marker = """CASE WHEN json_valid(settings_json) THEN
            (json_extract(settings_json, '$.collections_origin') = 'feed'
             OR json_extract(settings_json, '$.collections.origin') = 'feed') END"""
        return self._source_page(f"{where} AND {marker}", params, limit, offset)

    def list_sources(
        self,
        q: str | None,
        tag_names: list[str] | None,
        limit: int,
        offset: int,
        group_ids: list[int] | None = None,
        watchlist_id: int | None = None,
        source_type: str | None = None,
        health_status: str | None = None,
    ) -> tuple[list[SourceRow], int]:
        where_sql, params = self._source_selection(
            q, tag_names, group_ids, watchlist_id, source_type=source_type, health_status=health_status
        )
        return self._source_page(where_sql, params, limit, offset)

    def count_paused_sources(
        self,
        *,
        q: str | None = None,
        tag_names: list[str] | None = None,
        group_ids: list[int] | None = None,
        watchlist_id: int | None = None,
        source_type: str | None = None,
    ) -> int:
        where_sql, params = self._source_selection(
            q, tag_names, group_ids, watchlist_id, source_type=source_type, health_status="paused"
        )
        return int(
            self.backend.execute(
                f"SELECT COUNT(*) AS cnt FROM sources WHERE {where_sql}",  # nosec B608
                tuple(params),
            ).scalar
            or 0
        )

    def _source_page(
        self, where_sql: str, params: list[Any], limit: int, offset: int, *, connection: Any | None = None
    ) -> tuple[list[SourceRow], int]:
        """Use the same internally constructed predicates for both page and total."""
        count = self.backend.execute(
            f"SELECT COUNT(*) AS cnt FROM sources WHERE {where_sql}",  # nosec B608
            tuple(params),
            connection=connection,
        )
        total = int(count.scalar or 0)
        rows = self.backend.execute(
            f"""SELECT id, uid, user_id, name, url, source_type, active, settings_json, last_scraped_at,
                       etag, last_modified, defer_until, status, consec_not_modified, consec_errors,
                       last_success_at, created_at, updated_at
                FROM sources WHERE {where_sql}
                ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?""",  # nosec B608
            tuple(params + [limit, offset]),
            connection=connection,
        ).rows
        out: list[SourceRow] = []
        tags_map = self._fetch_tags_for_source_ids([int(r["id"]) for r in rows], connection=connection)
        for r in rows:
            sid = int(r.get("id"))
            out.append(SourceRow(tags=tags_map.get(sid, []), **r))
        return out, total

    def list_source_urls(self, watchlist_id: int | None = None) -> list[str]:
        """Return all source URLs owned by this user, optionally scoped to ``watchlist_id``."""
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if watchlist_id is not None:
            where.append(
                "EXISTS (SELECT 1 FROM reader_watchlist_sources ws WHERE ws.source_id = sources.id AND ws.watchlist_id = ?)"
            )
            params.append(int(watchlist_id))
        where_sql = " AND ".join(where)
        rows = self.backend.execute(
            f"SELECT url FROM sources WHERE {where_sql} ORDER BY id ASC",  # nosec B608
            tuple(params),
        ).rows
        return [str(r["url"]) for r in rows if r.get("url")]

    def update_source(
        self, source_id: int, patch: dict[str, Any], *, expected_source: SourceRow | None = None,
        connection: Any | None = None, linked_job: JobRow | None = None,
    ) -> SourceRow:
        """Apply a patch, optionally requiring the URL and type used for feed validation."""
        if not patch:
            return self.get_source(source_id, connection=connection)
        fields = []
        params: list[Any] = []
        if patch.get("active") and not self.get_source(source_id, connection=connection).active:
            # Switching a feed back on starts it clean; old errors would pause it again (ADR-116).
            fields.extend(["consec_errors = 0", "defer_until = NULL"])
            if patch.get("status") is None:
                fields.append("status = NULL")
        for key in ("name", "url", "source_type", "active", "settings_json", "status"):
            if key in patch and patch[key] is not None:
                fields.append(f"{key} = ?")
                val = patch[key]
                if key == "active":
                    val = 1 if bool(val) else 0
                params.append(val)
        if fields:
            source = self.get_source(source_id, connection=connection)
            now = _utcnow_iso()
            with (self.transaction() if connection is None else contextlib.nullcontext(connection)) as conn:
                if expected_source is not None and (expected_source.uid, expected_source.url, expected_source.source_type) != (
                    source.uid, source.url, source.source_type
                ):
                    raise WatchlistSourceConflictError("The source URL or type changed. Reload the source and try again.")
                seq = None
                if patch.get("url") is not None and patch["url"] != source.url:
                    seq = next_reader_sequence(self, conn, require_ready=False)
                    if linked_job and not linked_job.belongs_to_collections_feed(source):
                        raise WatchlistJobChangedError("Collections feed job does not match the source")
                    self._detach_source(source, conn, seq, linked_job_uid=linked_job.uid if linked_job else None)
                    fields.extend(
                        [
                            "uid = ?",
                            "created_at = ?",
                            "last_scraped_at = NULL",
                            "last_success_at = NULL",
                            "etag = NULL",
                            "last_modified = NULL",
                            "defer_until = NULL",
                            "consec_not_modified = 0",
                            "consec_errors = 0",
                        ]
                    )
                    # A validated Collections edit preserves the feed/job binding timestamp.
                    # Its new UID still invalidates prior work, entries and permissions.
                    new_uid = str(uuid4())
                    params.extend([new_uid, source.created_at if linked_job else now])
                    if patch.get("status") is None:
                        fields.append("status = NULL")
                fields.append("updated_at = ?")
                params.extend([now, source_id, self.user_id, source.uid])
                result = self.backend.execute(
                    f"UPDATE sources SET {', '.join(fields)} WHERE id = ? AND user_id = ? AND uid = ?",  # nosec B608
                    tuple(params),
                    connection=conn,
                )
                if not result.rowcount:
                    raise KeyError("source_not_found")
                if seq is not None:
                    if linked_job:
                        self.backend.execute(
                            """INSERT INTO watchlist_sources(watchlist_id,source_id,created_at,watchlist_uid,source_uid)
                               SELECT id,?,?,uid,? FROM watchlists WHERE user_id=? AND uid=? AND deleted_at IS NULL""",
                            (source_id, now, new_uid, self.user_id, linked_job.watchlist_uid), connection=conn,
                        )
                    refresh_scope(self, conn, seq=seq)
        # tags/group updates handled via separate helpers
        return self.get_source(source_id, connection=connection)

    def update_feed_and_job(
        self,
        source_id: int,
        source_patch: dict[str, Any],
        *,
        tags: list[str] | None,
        expected_job: JobRow,
        job_patch: dict[str, Any],
        expected_source: SourceRow | None = None,
    ) -> tuple[SourceRow, JobRow]:
        """Commit a feed's source, tags and version-checked job edit together."""
        with self.transaction() as conn:
            source = self.update_source(
                source_id, source_patch, expected_source=expected_source, connection=conn, linked_job=expected_job,
            )
            if not expected_job.belongs_to_collections_feed(source):
                raise WatchlistJobChangedError("Collections feed job does not match the source")
            job = self.update_job(expected_job.id, job_patch, expected_job=expected_job, connection=conn)
            if tags is not None:
                source.tags = self.set_source_tags(source_id, tags, connection=conn)
            return source, job

    def update_source_scrape_meta(
        self,
        source_id: int,
        *,
        source_uid: str | None = None,
        clear_validators: bool = False,
        last_scraped_at: str | None = None,
        etag: str | None = None,
        last_modified: str | None = None,
        defer_until: str | None = None,
        status: str | None = None,
        consec_not_modified: int | None = None,
        consec_errors: int | None = None,
        active: int | None = None,
        last_success_at: str | None = None,
    ) -> None:
        """Update scrape metadata fields for a source (idempotent, partial)."""
        fields: list[str] = []
        params: list[Any] = []
        if last_scraped_at is not None:
            fields.append("last_scraped_at = ?")
            params.append(last_scraped_at)
        if clear_validators:
            fields.extend(["etag = NULL", "last_modified = NULL"])
        elif etag is not None:
            fields.append("etag = ?")
            params.append(etag)
        if not clear_validators and last_modified is not None:
            fields.append("last_modified = ?")
            params.append(last_modified)
        if defer_until is not None:
            fields.append("defer_until = ?")
            params.append(defer_until)
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if consec_not_modified is not None:
            fields.append("consec_not_modified = ?")
            params.append(int(consec_not_modified))
        if consec_errors is not None:
            fields.append("consec_errors = ?")
            params.append(int(consec_errors))
        if last_success_at is not None:
            fields.append("last_success_at = ?")
            params.append(last_success_at)
        if active is not None:
            fields.append("active = ?")
            params.append(int(active))
        if not fields:
            return
        params.extend([source_id, self.user_id, source_uid])
        self.backend.execute(
            f"UPDATE sources SET {', '.join(fields)} WHERE id = ? AND user_id = ? AND uid=COALESCE(?,uid)",  # nosec B608
            tuple(params),
        )

    def clear_source_defer_until(self, source_id: int) -> None:
        self.backend.execute(
            "UPDATE sources SET defer_until = NULL WHERE id = ? AND user_id = ?",
            (source_id, self.user_id),
        )

    def set_source_tags(
        self, source_id: int, tag_names: list[str], *, connection: Any | None = None,
    ) -> list[str]:
        source_id = self._ensure_source_owner(source_id, connection=connection)
        tag_ids = self._ensure_tag_ids_with_connection(tag_names, connection)
        self.backend.execute("DELETE FROM source_tags WHERE source_id = ?", (source_id,), connection=connection)
        for tid in tag_ids:
            try:
                self.backend.execute(
                    "INSERT INTO source_tags (source_id, tag_id) VALUES (?, ?) ON CONFLICT(source_id, tag_id) DO NOTHING",
                    (source_id, tid),
                    connection=connection,
                )
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                if connection is not None:
                    raise
                self.backend.execute(
                    "INSERT INTO source_tags (source_id, tag_id) SELECT ?, ? WHERE NOT EXISTS (SELECT 1 FROM source_tags WHERE source_id = ? AND tag_id = ?)",
                    (source_id, tid, source_id, tid),
                )
        rows = self.backend.execute(
            "SELECT t.name FROM source_tags st JOIN tags t ON st.tag_id = t.id WHERE st.source_id = ?",
            (source_id,),
            connection=connection,
        ).rows
        return [r.get("name") for r in rows if r.get("name")]

    def _write_source_groups(self, source_id: int, source_uid: str, groups: dict[int, str], *, replace: bool) -> None:
        """Lock before deleting even an empty set, then reconcile the complete replacement once."""
        with self.transaction() as conn:
            seq = self._lock_source_relation(conn, source_id, source_uid)
            if replace:
                self.backend.execute(
                    "DELETE FROM source_groups WHERE source_uid = ? AND source_id = ?",
                    (source_uid, source_id),
                    connection=conn,
                )
            for group_id, group_uid in groups.items():
                linked = self.backend.execute(
                    """INSERT INTO source_groups (source_id, group_id, source_uid, group_uid)
                       SELECT ?, id, ?, uid FROM groups WHERE id = ? AND user_id = ? AND uid = ?
                       ON CONFLICT(source_id, group_id) DO UPDATE SET
                          source_uid = excluded.source_uid, group_uid = excluded.group_uid""",
                    (source_id, source_uid, group_id, self.user_id, group_uid),
                    connection=conn,
                )
                if not linked.rowcount:
                    raise ValueError("group_not_found")
            refresh_scope(self, conn, source_uid=source_uid, seq=seq)

    def set_source_groups(self, source_id: int, group_ids: list[int]) -> list[int]:
        """Apply one whole selection to the source observed by this request."""
        source = self.get_source(source_id)
        groups = self._validate_group_ids_for_user(group_ids)
        self._write_source_groups(source.id, source.uid, groups, replace=True)
        return list(groups)

    def get_source_group_ids(self, source_id: int) -> list[int]:
        """Return group IDs for a single source, ordered."""
        source = self.get_source(source_id)
        rows = self.backend.execute(
            """SELECT group_id FROM reader_source_groups
               WHERE user_id = ? AND source_id = ? AND source_uid = ? ORDER BY group_id""",
            (self.user_id, source.id, source.uid),
        ).rows
        return [int(row["group_id"]) for row in rows]

    def get_source_group_ids_batch(self, source_ids: list[int]) -> dict[int, list[int]]:
        """Read live source/group pairs for this owner in a single statement."""
        result: dict[int, list[int]] = {}
        for value in source_ids:
            with contextlib.suppress(TypeError, ValueError):
                result[int(value)] = []
        if not result:
            return {}
        placeholders = ",".join("?" for _ in result)
        rows = self.backend.execute(
            f"""SELECT source_id, group_id FROM reader_source_groups
                WHERE user_id = ? AND source_id IN ({placeholders})
                ORDER BY source_id, group_id""",  # nosec B608
            (self.user_id, *result),
        ).rows
        for row in rows:
            result[int(row["source_id"])].append(int(row["group_id"]))
        return result

    def _remove_job_selector(
        self, keys: tuple[str, str], target: int, conn: Any, *, linked_job_uid: str | None = None
    ) -> None:
        """Detach numeric selectors before an integer source or group can be reused."""
        jobs = self.backend.execute(
            "SELECT uid, scope_json FROM scrape_jobs WHERE user_id = ? AND scope_json IS NOT NULL",
            (self.user_id,),
            connection=conn,
        ).rows
        for job in jobs:
            if job["uid"] == linked_job_uid:
                # The Collections transaction owns the observed revision of this job.
                continue
            try:
                scope = json.loads(job["scope_json"])
            except json.JSONDecodeError:
                continue  # An invalid legacy scope has no usable selectors.
            if not isinstance(scope, dict):
                continue
            changed = False
            for key in keys:
                values = scope.get(key)
                if isinstance(values, list):
                    scope[key] = [value for value in values if str(value) != str(target)]
                    changed |= scope[key] != values
            if changed:
                self.backend.execute(
                    "UPDATE scrape_jobs SET scope_json = ?, updated_at = ? WHERE user_id = ? AND uid = ?",
                    (json.dumps(scope), _utcnow_iso(), self.user_id, job["uid"]),
                    connection=conn,
                )

    def _detach_source(
        self, source: SourceRow, conn: Any, seq: int, *,
        linked_job_uid: str | None = None, reversible: bool = False,
    ) -> None:
        """Detach scopes, deduplication and pending callbacks under the caller's owner lock."""
        invalidate_reader_identity(self, conn, source.uid, source_id=source.id, seq=seq)
        self._remove_job_selector(("sources", "source_ids"), source.id, conn, linked_job_uid=linked_job_uid)
        self.backend.execute(
            "DELETE FROM source_groups WHERE source_uid = ? AND source_id = ?",
            (source.uid, source.id),
            connection=conn,
        )
        self.backend.execute(
            "DELETE FROM watchlist_sources WHERE source_uid = ? AND source_id = ?",
            (source.uid, source.id),
            connection=conn,
        )
        if not reversible:
            self.backend.execute(
                "DELETE FROM source_seen_items WHERE source_uid = ? AND source_id = ?",
                (source.uid, source.id),
                connection=conn,
            )
        self.backend.execute("DELETE FROM source_tags WHERE source_id = ?", (source.id,), connection=conn)
        self.backend.execute(
            "DELETE FROM feed_websub_subscriptions WHERE source_id = ? AND user_id = ?",
            (source.id, self.user_id),
            connection=conn,
        )

    def delete_source(self, source_id: int) -> bool:
        with self.transaction() as conn:
            try:
                source = self.get_source(source_id, connection=conn)
            except KeyError:
                return False
            return self._delete_observed_source(source, connection=conn)

    def _delete_observed_source(
        self, source: SourceRow, *, connection: Any, linked_job_uid: str | None = None
    ) -> bool:
        seq = next_reader_sequence(self, connection, require_ready=False)
        deleted = self.backend.execute(
            "DELETE FROM sources WHERE id = ? AND user_id = ? AND updated_at = ? AND uid = ?",
            (source.id, self.user_id, source.updated_at, source.uid), connection=connection,
        )
        if not deleted.rowcount:
            return False
        self._detach_source(source, connection, seq, linked_job_uid=linked_job_uid)
        refresh_scope(self, connection, source_uid=source.uid, seq=seq)
        return True

    def delete_feed_and_job(
        self, source: SourceRow, *, linked_job_id: int | None, expected_job: JobRow | None, retire_schedule: bool,
    ) -> None:
        """Commit the observed feed/job deletions and retirement intent together."""
        with self.transaction() as conn:
            if not self._delete_observed_source(
                source, connection=conn, linked_job_uid=expected_job.uid if expected_job else None,
            ):
                raise WatchlistJobChangedError("Collections feed changed")
            if expected_job is not None:
                if expected_job.id != linked_job_id or not expected_job.belongs_to_collections_feed(source):
                    raise WatchlistJobChangedError("Collections feed job does not match the source")
                self._delete_observed_job(expected_job, retire_schedule=retire_schedule, connection=conn)
            elif linked_job_id is not None:
                # Restore consumes this same record before inserting the live job.
                undo = self.backend.execute(
                    """DELETE FROM deleted_jobs WHERE user_id = ? AND job_id = ? RETURNING payload_json""",
                    (self.user_id, linked_job_id), connection=conn,
                ).first
                if undo:
                    try:
                        payload = json.loads(undo["payload_json"])
                    except (TypeError, ValueError):
                        payload = None
                    if (
                        not isinstance(payload, dict)
                        or payload.get("collections_feed_binding_json") != _collections_feed_binding(source)
                    ):
                        raise WatchlistJobChangedError("Collections feed job undo does not match the source")
                # Restore and re-delete can move the record again; read both states in one snapshot.
                if self.backend.execute(
                    """SELECT id FROM scrape_jobs WHERE id = ? AND user_id = ?
                       UNION ALL SELECT job_id FROM deleted_jobs WHERE job_id = ? AND user_id = ?""",
                    (linked_job_id, self.user_id, linked_job_id, self.user_id), connection=conn,
                ).first:
                    raise WatchlistJobChangedError("Collections feed job reappeared")

    def delete_source_reversible(
        self,
        source_id: int,
        *,
        undo_window_seconds: int,
    ) -> tuple[bool, str | None]:
        self._purge_expired_deleted_records()
        try:
            src = self.get_source(source_id)
        except KeyError:
            return False, None

        payload = {
            "id": int(src.id),
            "uid": src.uid,
            "name": src.name,
            "url": src.url,
            "source_type": src.source_type,
            "active": bool(src.active),
            "settings_json": src.settings_json,
            "last_scraped_at": src.last_scraped_at,
            "etag": src.etag,
            "last_modified": src.last_modified,
            "defer_until": src.defer_until,
            "status": src.status,
            "consec_not_modified": src.consec_not_modified,
            "consec_errors": src.consec_errors,
            "last_success_at": src.last_success_at,
            "created_at": src.created_at,
            "updated_at": src.updated_at,
            "tags": list(src.tags or []),
            "group_uids": [self.get_group(gid).uid for gid in self.get_source_group_ids(source_id)],
            "watchlist_uids": [
                self.get_watchlist(wid, include_deleted=True).uid
                for wid in self.list_source_watchlist_ids(source_id, include_deleted=True)
            ],
        }
        deleted_at = _utcnow_iso()
        expires_at = self._restore_expires_at(undo_window_seconds)

        with self.transaction() as conn:
            seq = next_reader_sequence(self, conn, require_ready=False)
            saved = self.backend.execute(
                """
                INSERT INTO deleted_sources (user_id, source_id, payload_json, deleted_at, expires_at)
                SELECT ?, ?, ?, ?, ?
                WHERE NOT EXISTS (SELECT 1 FROM deleted_sources WHERE source_id=?)
                  AND NOT EXISTS (
                      SELECT 1 FROM watchlist_undo_conflicts WHERE resource='source' AND resource_id=?
                  )
                ON CONFLICT(user_id, source_id) DO NOTHING
                """,
                (
                    self.user_id,
                    source_id,
                    json.dumps(payload, ensure_ascii=False),
                    deleted_at,
                    expires_at,
                    source_id,
                    source_id,
                ),
                connection=conn,
            )
            if not saved.rowcount:
                raise ValueError("source_delete_identity_conflict")
            self._detach_source(src, conn, seq, reversible=True)
            deleted = self.backend.execute(
                "DELETE FROM sources WHERE id = ? AND user_id = ? AND uid = ?",
                (source_id, self.user_id, src.uid),
                connection=conn,
            )
            if deleted.rowcount <= 0:
                raise KeyError("source_not_found")
            refresh_scope(self, conn, source_uid=src.uid, seq=seq)
        return True, expires_at

    def restore_source(self, source_id: int) -> SourceRow:
        row = self.backend.execute(
            "SELECT payload_json, expires_at FROM deleted_sources WHERE user_id = ? AND source_id = ?",
            (self.user_id, source_id),
        ).first
        if not row:
            raise KeyError("source_restore_not_found")

        expires_at = row.get("expires_at")
        if self._is_restore_expired(str(expires_at) if expires_at is not None else None):
            discard_watchlist_undo(self.backend, "source", self.user_id, source_id, row)
            raise KeyError("source_restore_expired")

        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            payload = None
        if not isinstance(payload, dict):
            discard_watchlist_undo(self.backend, "source", self.user_id, source_id, row)
            raise KeyError("source_restore_invalid_payload")

        url = str(payload.get("url") or "").strip()
        source_type = str(payload.get("source_type") or "").strip()
        name = str(payload.get("name") or "").strip() or url
        if not url or not source_type:
            discard_watchlist_undo(self.backend, "source", self.user_id, source_id, row)
            raise KeyError("source_restore_invalid_payload")

        created_at = str(payload.get("created_at") or _utcnow_iso())
        updated_at = str(payload.get("updated_at") or created_at)
        raw_tags = payload.get("tags")
        tags = dedupe_keywords(raw_tags if isinstance(raw_tags, list) else [])
        source_uid = payload.get("uid") or str(uuid4())
        with self.transaction() as conn:
            if self._is_restore_expired(expires_at):
                raise KeyError("source_restore_expired")
            claim_watchlist_undo(self.backend, conn, "source", self.user_id, source_id, row)
            seq = next_reader_sequence(self, conn, require_ready=False)
            conflict = self.backend.execute(
                "SELECT id FROM sources WHERE user_id = ? AND url = ?",
                (self.user_id, url),
                connection=conn,
            ).first
            if conflict and int(conflict.get("id") or 0) != int(source_id):
                raise ValueError("source_restore_url_conflict")

            inserted = self.backend.execute(
                """
                INSERT INTO sources (
                    id, user_id, uid, name, url, source_type, active, settings_json,
                    last_scraped_at, etag, last_modified, defer_until, status,
                    consec_not_modified, consec_errors, last_success_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING RETURNING id
                """,
                (
                    source_id,
                    self.user_id,
                    source_uid,
                    name,
                    url,
                    source_type,
                    int(bool(payload.get("active", True))),
                    payload.get("settings_json"),
                    payload.get("last_scraped_at"),
                    payload.get("etag"),
                    payload.get("last_modified"),
                    payload.get("defer_until"),
                    payload.get("status"),
                    int(payload.get("consec_not_modified") or 0),
                    int(payload.get("consec_errors") or 0),
                    payload.get("last_success_at"),
                    created_at,
                    updated_at,
                ),
                connection=conn,
            ).first
            if not inserted:
                raise ValueError("source_restore_url_conflict")


            tag_ids = self._ensure_tag_ids_with_connection(tags, connection=conn)
            self.backend.execute("DELETE FROM source_tags WHERE source_id = ?", (source_id,), connection=conn)
            for tag_id in tag_ids:
                self.backend.execute(
                    """
                    INSERT INTO source_tags (source_id, tag_id) VALUES (?, ?)
                    ON CONFLICT(source_id, tag_id) DO NOTHING
                    """,
                    (source_id, tag_id),
                    connection=conn,
                )

            for group_uid in payload.get("group_uids", []):
                self.backend.execute(
                    """INSERT INTO source_groups (source_id, source_uid, group_id, group_uid)
                       SELECT ?, ?, id, uid FROM groups WHERE user_id = ? AND uid = ?""",
                    (source_id, source_uid, self.user_id, group_uid),
                    connection=conn,
                )
            for watchlist_uid in payload.get("watchlist_uids", []):
                self.backend.execute(
                    """INSERT INTO watchlist_sources (source_id, source_uid, watchlist_id, watchlist_uid, created_at)
                       SELECT ?, ?, id, uid, ? FROM watchlists WHERE user_id = ? AND uid = ?""",
                    (source_id, source_uid, _utcnow_iso(), self.user_id, watchlist_uid),
                    connection=conn,
                )

            refresh_scope(self, conn, source_uid=source_uid, seq=seq)

        return self.get_source(source_id)

    def list_sources_by_group_ids(
        self,
        group_ids: list[int],
        *,
        active_only: bool = True,
        limit: int = 500,
        offset: int = 0,
    ) -> list[SourceRow]:
        """Return sources that belong to any of the provided group IDs (OR semantics).

        Results are capped by ``limit`` (default 500, newest first) so the
        previously unbounded listing cannot fan out into an arbitrary number
        of per-source tag queries; page with ``offset`` for larger groups.
        """
        if not group_ids:
            return []
        placeholders = ",".join(["?"] * len(group_ids))
        active_clause = "AND s.active = 1" if active_only else ""
        rows = self.backend.execute(
            """
            SELECT s.id, s.uid, s.user_id, s.name, s.url, s.source_type, s.active, s.settings_json,
                   s.last_scraped_at, s.etag, s.last_modified, s.defer_until, s.status,
                   s.consec_not_modified, s.consec_errors, s.last_success_at, s.created_at, s.updated_at
            FROM sources s
            WHERE s.user_id = ? {active_clause}
              AND EXISTS (
                SELECT 1 FROM reader_source_groups sg
                WHERE sg.source_id = s.id AND sg.group_id IN ({placeholders})
              )
            ORDER BY s.created_at DESC, s.id DESC
            LIMIT ? OFFSET ?
            """.format_map(locals()),  # nosec B608
            (self.user_id, *group_ids, int(limit), int(offset)),
        ).rows
        out: list[SourceRow] = []
        tags_map = self._fetch_tags_for_source_ids([int(r.get("id")) for r in rows])
        for r in rows:
            sid = int(r.get("id"))
            out.append(SourceRow(tags=tags_map.get(sid, []), **r))
        return out

    # ------------------------
    # Groups
    # ------------------------
    def create_group(self, name: str, description: str | None, parent_group_id: int | None) -> GroupRow:
        if parent_group_id is not None:
            self.get_group(parent_group_id)
        # Idempotent by (user_id, name)
        try:
            res = self._execute_insert(
                "INSERT INTO groups (user_id, name, description, parent_group_id) VALUES (?, ?, ?, ?)",
                (self.user_id, name, description, parent_group_id),
            )
            new_id = self._extract_lastrowid(res)
            if not new_id:
                raise RuntimeError("failed_to_create_group")
            return self.get_group(new_id)
        except (*_WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS, _DatabaseError):
            # On UNIQUE violation, fetch existing
            row = self.backend.execute(
                "SELECT id FROM groups WHERE user_id = ? AND name = ?",
                (self.user_id, name),
            ).first
            if not row:
                # Re-raise original path if not found
                raise
            return self.get_group(int(row.get("id")))

    def get_group(self, group_id: int) -> GroupRow:
        row = self.backend.execute(
            "SELECT id, uid, user_id, name, description, parent_group_id FROM groups WHERE id = ? AND user_id = ?",
            (group_id, self.user_id),
        ).first
        if not row:
            raise KeyError("group_not_found")
        return GroupRow(**row)

    def list_groups(self, q: str | None, limit: int, offset: int) -> tuple[list[GroupRow], int]:
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if q:
            where.append("name LIKE ?")
            params.append(f"%{q}%")
        total = int(self.backend.execute(f"SELECT COUNT(*) AS cnt FROM groups WHERE {' AND '.join(where)}", tuple(params)).scalar or 0)  # nosec B608
        rows = self.backend.execute(
            f"SELECT id, uid, user_id, name, description, parent_group_id FROM groups WHERE {' AND '.join(where)} ORDER BY name LIMIT ? OFFSET ?",  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        return [GroupRow(**r) for r in rows], total

    def update_group(self, group_id: int, patch: dict[str, Any]) -> GroupRow:
        fields = []
        params: list[Any] = []
        for key in ("name", "description"):
            if key in patch and patch[key] is not None:
                fields.append(f"{key} = ?")
                params.append(patch[key])
        if "parent_group_id" in patch:
            if patch["parent_group_id"] is not None:
                self.get_group(patch["parent_group_id"])
            fields.append("parent_group_id = ?")
            params.append(patch["parent_group_id"])
        if fields:
            params.extend([group_id, self.user_id])
            self.backend.execute(
                f"UPDATE groups SET {', '.join(fields)} WHERE id = ? AND user_id = ?",  # nosec B608
                tuple(params),
            )
        return self.get_group(group_id)

    def count_sources_by_group_ids(
        self,
        group_ids: list[int],
        *,
        watchlist_id: int | None = None,
    ) -> dict[int, int]:
        unique_ids = list(dict.fromkeys(int(gid) for gid in group_ids))
        if not unique_ids:
            return {}
        placeholders = ",".join("?" for _ in unique_ids)
        where = [
            f"sg.group_id IN ({placeholders})",
            "s.user_id = ?",
        ]
        params: list[Any] = [*unique_ids, self.user_id]
        if watchlist_id is not None:
            where.append(
                "EXISTS (SELECT 1 FROM reader_watchlist_sources ws WHERE ws.source_id = s.id AND ws.watchlist_id = ?)"
            )
            params.append(int(watchlist_id))
        rows = self.backend.execute(
            f"""
            SELECT sg.group_id, COUNT(DISTINCT sg.source_id) AS cnt
            FROM reader_source_groups sg
            JOIN sources s ON s.id = sg.source_id
            WHERE {' AND '.join(where)}
            GROUP BY sg.group_id
            """,  # nosec B608
            tuple(params),
        ).rows
        return {int(r["group_id"]): int(r.get("cnt") or 0) for r in rows}

    def delete_group(self, group_id: int) -> bool:
        with self.transaction() as conn:
            # Group replacements acquire the owner before the relationship rows.
            seq = next_reader_sequence(self, conn, require_ready=False)
            uid = self.backend.execute(
                "DELETE FROM groups WHERE id = ? AND user_id = ? RETURNING uid",
                (group_id, self.user_id),
                connection=conn,
            ).scalar
            if not uid:
                return False
            self.backend.execute(
                "DELETE FROM source_groups WHERE group_uid = ? AND group_id = ?", (uid, group_id), connection=conn
            )
            self.backend.execute(
                "UPDATE groups SET parent_group_id = NULL WHERE parent_group_id = ? AND user_id = ?",
                (group_id, self.user_id),
                connection=conn,
            )
            invalidate_reader_identity(self, conn, uid, seq=seq)
            self._remove_job_selector(("groups", "group_ids"), group_id, conn)
            refresh_scope(self, conn, seq=seq)
        return True

    # ------------------------
    # Jobs & Runs
    # ------------------------
    def create_job(
        self,
        *,
        name: str,
        description: str | None,
        scope_json: str | None,
        schedule_expr: str | None,
        schedule_timezone: str | None,
        active: bool,
        max_concurrency: int | None,
        per_host_delay_ms: int | None,
        retry_policy_json: str | None,
        output_prefs_json: str | None,
        job_filters_json: str | None = None,
        watchlist_id: int | None = None,
        collections_feed: SourceRow | None = None,
        next_run_at: str | None = None,
        connection: Any | None = None,
    ) -> JobRow:
        now = _utcnow_iso()
        binding = None
        if collections_feed is not None:
            owner_source = self.get_source(collections_feed.id, connection=connection)
            if collections_feed.user_id != self.user_id or owner_source.created_at != collections_feed.created_at:
                raise WatchlistJobChangedError("Collections feed source changed")
            binding = _collections_feed_binding(owner_source)
        target_watchlist_id = int(watchlist_id) if watchlist_id is not None else int(self.ensure_default_watchlist().id)
        watchlist = self.get_watchlist(target_watchlist_id, connection=connection)
        id_sql = next_watchlist_id_sql(self.backend, "job")
        res = self._execute_insert(
            f"""
            INSERT INTO scrape_jobs (id, user_id, name, description, scope_json, schedule_expr, active, max_concurrency,
            per_host_delay_ms, retry_policy_json, output_prefs_json, job_filters_json, schedule_timezone, watchlist_id, watchlist_uid,
            created_at, updated_at, next_run_at, collections_feed_binding_json)
            VALUES ({id_sql}, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,  # nosec B608 - id_sql contains only fixed backend allocation expressions
            (
                self.user_id,
                name,
                description,
                scope_json,
                schedule_expr,
                1 if active else 0,
                max_concurrency,
                per_host_delay_ms,
                retry_policy_json,
                output_prefs_json,
                job_filters_json,
                schedule_timezone,
                target_watchlist_id,
                watchlist.uid,
                now,
                now,
                next_run_at,
                binding,
            ),
            connection=connection,
        )
        new_id = self._extract_lastrowid(res)
        if not new_id:
            raise RuntimeError("failed_to_create_job")
        return self.get_job(new_id, connection=connection)

    def get_job(self, job_id: int, *, connection: Any | None = None) -> JobRow:
        if isinstance(job_id, bool) or not isinstance(job_id, int) or not (0 < job_id < 2**63):
            raise KeyError("job_not_found")
        row = self.backend.execute(
            """
            SELECT id, uid, watchlist_uid, user_id, name, description, scope_json, schedule_expr, schedule_timezone, active,
                   max_concurrency, per_host_delay_ms, retry_policy_json, output_prefs_json, job_filters_json,
                   created_at, updated_at, last_run_at, next_run_at, wf_schedule_id, watchlist_id,
                   collections_feed_binding_json
            FROM scrape_jobs WHERE id = ? AND user_id = ?
            """,
            (job_id, self.user_id),
            connection=connection,
        ).first
        if not row:
            raise KeyError("job_not_found")
        return JobRow(**row)

    def get_jobs_by_ids(self, job_ids: Iterable[int]) -> dict[int, JobRow]:
        """Hydrate existing owner-scoped bindings in batches within parameter limits."""
        ids = list(dict.fromkeys(job_id for job_id in job_ids if 0 < job_id < 2**63))
        jobs: dict[int, JobRow] = {}
        for start in range(0, len(ids), _SOURCE_TAG_BATCH_CHUNK):
            chunk = ids[start : start + _SOURCE_TAG_BATCH_CHUNK]
            marks = ",".join("?" for _ in chunk)
            rows = self.backend.execute(
                f"""SELECT id, uid, watchlist_uid, user_id, name, description, scope_json, schedule_expr, schedule_timezone, active,
                           max_concurrency, per_host_delay_ms, retry_policy_json, output_prefs_json, job_filters_json,
                           created_at, updated_at, last_run_at, next_run_at, wf_schedule_id, watchlist_id,
                           collections_feed_binding_json
                    FROM scrape_jobs WHERE user_id = ? AND id IN ({marks})""",  # nosec B608 - bound values only
                (self.user_id, *chunk),
            ).rows
            jobs.update((row["id"], JobRow(**row)) for row in rows)
        return jobs

    def list_jobs(
        self,
        q: str | None,
        limit: int,
        offset: int,
        watchlist_id: int | None = None,
        active: bool | None = None,
    ) -> tuple[list[JobRow], int]:
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if q:
            where.append("(name LIKE ? OR description LIKE ?)")
            like = f"%{q}%"
            params.extend([like, like])
        if watchlist_id is not None:
            where.append("watchlist_id = ?")
            params.append(int(watchlist_id))
        if active is not None:
            where.append("active = ?")
            params.append(1 if active else 0)
        where_sql = " AND ".join(where)
        total = int(
            self.backend.execute(
                f"SELECT COUNT(*) AS cnt FROM scrape_jobs WHERE {where_sql}",  # nosec B608
                tuple(params),
            ).scalar
            or 0
        )
        rows = self.backend.execute(
            f"""SELECT id, uid, watchlist_uid, user_id, name, description, scope_json, schedule_expr, schedule_timezone, active,
                       max_concurrency, per_host_delay_ms, retry_policy_json, output_prefs_json, job_filters_json,
                       created_at, updated_at, last_run_at, next_run_at, wf_schedule_id, watchlist_id,
                       collections_feed_binding_json
                FROM scrape_jobs WHERE {where_sql} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?""",  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        return [JobRow(**r) for r in rows], total

    def set_job_filters(self, job_id: int, filters: Any | None) -> JobRow:
        """Replace the job's filters payload.

        Accepts either a dict (e.g., {"filters": [...]}) or a raw list of filter objects.
        Passing None clears the filters (sets NULL).
        Returns the updated JobRow.
        """
        if filters is None:
            payload_json = None
        else:
            try:
                if isinstance(filters, dict):
                    payload = filters
                elif isinstance(filters, list):
                    payload = {"filters": filters}
                else:
                    # Fallback to best-effort JSON-serializable form
                    payload = {"filters": filters}
                payload_json = json.dumps(payload, ensure_ascii=False)
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                payload_json = None
        # Use update_job to ensure updated_at is maintained
        return self.update_job(job_id, {"job_filters_json": payload_json})

    def get_job_filters(self, job_id: int) -> dict[str, Any]:
        """Fetch and parse the job's filters payload.

        Returns a dict in the normalized shape {"filters": [...]}. Invalid or missing
        payloads yield {"filters": []}.
        """
        payload = self._parse_job_filters(self.get_job(job_id).job_filters_json)
        return {"filters": payload["filters"]}

    @staticmethod
    def _parse_job_filters(raw: str | None) -> dict[str, Any]:
        """Normalize legacy lists while retaining settings on object-shaped payloads."""
        try:
            data = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            return {"filters": []}
        if isinstance(data, list):
            return {"filters": data}
        if not isinstance(data, dict):
            return {"filters": []}
        if not isinstance(data.get("filters"), list):
            data["filters"] = []
        return data

    def append_job_filters(self, job_id: int, additions: list[dict[str, Any]]) -> dict[str, Any]:
        """Append an ordered batch and read back this writer's snapshot before releasing the lock."""
        if not additions:
            return self._parse_job_filters(self.get_job(job_id).job_filters_json)

        with self.transaction() as conn:
            # SQLite already holds the writer lock via BEGIN IMMEDIATE.
            query = "SELECT job_filters_json FROM scrape_jobs WHERE id = ? AND user_id = ?"
            if self.backend.backend_type == BackendType.POSTGRESQL:
                query += " FOR UPDATE"

            def read_payload() -> dict[str, Any]:
                row = self.backend.execute(query, (job_id, self.user_id), connection=conn).first
                if not row:
                    raise KeyError("job_not_found")
                return self._parse_job_filters(row["job_filters_json"])

            payload = read_payload()
            payload["filters"].extend(additions)
            self.backend.execute(
                "UPDATE scrape_jobs SET job_filters_json = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                (json.dumps(payload, ensure_ascii=False), _utcnow_iso(), job_id, self.user_id),
                connection=conn,
            )
            return read_payload()

    def update_job(
        self, job_id: int, patch: dict[str, Any], *,
        expected_job: JobRow | None = None, connection: Any | None = None,
    ) -> JobRow:
        if not patch:
            return self.get_job(job_id, connection=connection)
        fields: list[str] = []
        params: list[Any] = []
        for key in (
            "name",
            "description",
            "scope_json",
            "schedule_expr",
            "schedule_timezone",
            "active",
            "max_concurrency",
            "per_host_delay_ms",
            "retry_policy_json",
            "output_prefs_json",
            "job_filters_json",
            "watchlist_id",
        ):
            if key == "schedule_expr" and key in patch and not patch[key]:
                # Explicit manual mode also invalidates the old projected run.
                fields.extend(("schedule_expr = NULL", "next_run_at = NULL"))
                continue
            if key in patch and (patch[key] is not None or key == "job_filters_json"):
                fields.append(f"{key} = ?")
                val = patch[key]
                if key == "schedule_expr" and str(val).strip():
                    fields.append(
                        "wf_schedule_id = CASE WHEN NULLIF(TRIM(schedule_expr), '') IS NULL THEN NULL ELSE wf_schedule_id END"
                    )
                if key == "active":
                    val = 1 if bool(val) else 0
                if key == "watchlist_id":
                    val = int(val)
                    watchlist = self.get_watchlist(val, connection=connection)
                    fields.append("watchlist_uid = ?")
                    params.append(val)
                    val = watchlist.uid
                params.append(val)
        if fields:
            fields.append("updated_at = ?")
            params.append(_utcnow_iso())
            params.extend([job_id, self.user_id])
            where = "id = ? AND user_id = ?"
            if expected_job is not None:
                where += " AND updated_at = ? AND COALESCE(wf_schedule_id, '') = ?"
                params.extend([expected_job.updated_at, expected_job.wf_schedule_id or ""])
            result = self.backend.execute(
                f"UPDATE scrape_jobs SET {', '.join(fields)} WHERE {where}",  # nosec B608
                tuple(params),
                connection=connection,
            )
            if expected_job is not None and not result.rowcount:
                self.get_job(job_id, connection=connection)  # Preserve the missing-job error.
                raise WatchlistJobChangedError("Watchlist job changed")
        return self.get_job(job_id, connection=connection)

    def _detach_job(self, job: JobRow, conn: Any) -> None:
        """Expire pending runs and discard links whose integer job key could be reused."""
        invalidate_reader_identity(self, conn, job.uid)
        self.backend.execute(
            """UPDATE scraped_items SET run_id=NULL,job_id=NULL,monitor_uid=NULL
               WHERE user_id=? AND monitor_uid=? AND ingestion_outcome='ingested'
               AND substr(delivery_key,1,7)<>'legacy:'""",
            (self.user_id, job.uid),
            connection=conn,
        )
        self.backend.execute("DELETE FROM watchlist_clusters WHERE job_id = ?", (job.id,), connection=conn)
        self.backend.execute(
            """UPDATE scrape_runs SET status = 'cancelled', finished_at = ?
               WHERE user_id = ? AND job_id = ? AND monitor_uid = ? AND status IN ('queued', 'running')""",
            (_utcnow_iso(), self.user_id, job.id, job.uid),
            connection=conn,
        )

    def delete_job(self, job_id: int) -> bool:
        try:
            job = self.get_job(job_id)
        except KeyError:
            return False
        with self.transaction() as conn:
            result = self.backend.execute(
                "DELETE FROM scrape_jobs WHERE id = ? AND user_id = ? AND uid = ?",
                (job_id, self.user_id, job.uid),
                connection=conn,
            )
            if result.rowcount:
                self._detach_job(job, conn)
        return bool(result.rowcount)

    def _scope_refs(
        self, scope_json: str | None, conn: Any, expected: dict[str, Any] | None = None
    ) -> tuple[str | None, dict[str, dict[str, str]]]:
        """Freeze direct selectors for undo, or retain only matching live identities."""
        if not scope_json:
            return None, {}
        try:
            scope = json.loads(scope_json)
        except json.JSONDecodeError:
            return None, {}
        if not isinstance(scope, dict):
            return None, {}
        refs: dict[str, dict[str, str]] = {}
        for key in ("sources", "source_ids", "groups", "group_ids"):
            values = scope.get(key)
            if not isinstance(values, list):
                continue
            refs[key] = {}
            for value in values:
                if not str(value).isdigit():
                    continue
                uid = self.backend.execute(
                    (
                        "SELECT uid FROM sources WHERE id = ? AND user_id = ?"
                        if key in {"sources", "source_ids"}
                        else "SELECT uid FROM groups WHERE id = ? AND user_id = ?"
                    ),
                    (int(value), self.user_id),
                    connection=conn,
                ).scalar
                if uid and (expected is None or expected.get(key, {}).get(str(value)) == uid):
                    refs[key][str(value)] = uid
            scope[key] = [value for value in values if str(value) in refs[key]]
        return json.dumps(scope), refs

    def _delete_observed_job(self, job: JobRow, *, retire_schedule: bool, connection: Any) -> None:
        deleted = self.backend.execute(
            """DELETE FROM scrape_jobs WHERE id = ? AND user_id = ? AND updated_at = ?
               AND COALESCE(wf_schedule_id, '') = ?""",
            (job.id, self.user_id, job.updated_at, job.wf_schedule_id or ""),
            connection=connection,
        )
        if not deleted.rowcount:
            raise WatchlistJobChangedError("Watchlist job changed")
        self._detach_job(job, connection)
        if retire_schedule and job.wf_schedule_id:
            self._record_job_schedule_retirement(job.id, job.wf_schedule_id, connection=connection)

    def delete_job_reversible(
        self,
        job_id: int,
        *,
        undo_window_seconds: int,
        expected_job: JobRow | None = None,
        retire_schedule: bool = False,
        detach_schedule: bool = False,
    ) -> tuple[bool, str | None]:
        self._purge_expired_deleted_records()
        try:
            job = self.get_job(job_id)
        except KeyError:
            return False, None
        if expected_job is not None and (job.updated_at, job.wf_schedule_id) != (
            expected_job.updated_at, expected_job.wf_schedule_id,
        ):
            raise WatchlistJobChangedError("Watchlist job changed")

        payload = {
            "id": int(job.id),
            "uid": job.uid,
            "watchlist_uid": job.watchlist_uid,
            "name": job.name,
            "description": job.description,
            "scope_json": job.scope_json,
            "schedule_expr": job.schedule_expr,
            "schedule_timezone": job.schedule_timezone,
            "active": bool(job.active),
            "max_concurrency": job.max_concurrency,
            "per_host_delay_ms": job.per_host_delay_ms,
            "retry_policy_json": job.retry_policy_json,
            "output_prefs_json": job.output_prefs_json,
            "job_filters_json": job.job_filters_json,
            "created_at": job.created_at,
            "updated_at": job.updated_at,
            "last_run_at": job.last_run_at,
            "next_run_at": job.next_run_at,
            "wf_schedule_id": None if (detach_schedule or retire_schedule) else job.wf_schedule_id,
            "watchlist_id": job.watchlist_id,
            "collections_feed_binding_json": job.collections_feed_binding_json,
        }
        deleted_at = _utcnow_iso()
        expires_at = self._restore_expires_at(undo_window_seconds)

        with self.transaction() as conn:
            _, payload["scope_refs"] = self._scope_refs(job.scope_json, conn)
            saved = self.backend.execute(
                """
                INSERT INTO deleted_jobs (user_id, job_id, payload_json, deleted_at, expires_at)
                SELECT ?, ?, ?, ?, ?
                WHERE NOT EXISTS (SELECT 1 FROM deleted_jobs WHERE job_id=?)
                  AND NOT EXISTS (
                      SELECT 1 FROM watchlist_undo_conflicts WHERE resource='job' AND resource_id=?
                  )
                ON CONFLICT(user_id, job_id) DO NOTHING
                """,
                (
                    self.user_id,
                    job_id,
                    json.dumps(payload, ensure_ascii=False),
                    deleted_at,
                    expires_at,
                    job_id,
                    job_id,
                ),
                connection=conn,
            )
            if not saved.rowcount:
                raise WatchlistJobIdentityConflictError("job_delete_identity_conflict")
            self._delete_observed_job(job, retire_schedule=retire_schedule, connection=conn)
        return True, expires_at

    def restore_job(self, job_id: int) -> JobRow:
        row = self.backend.execute(
            "SELECT payload_json, expires_at FROM deleted_jobs WHERE user_id = ? AND job_id = ?",
            (self.user_id, job_id),
        ).first
        if not row:
            raise KeyError("job_restore_not_found")

        expires_at = row.get("expires_at")
        if self._is_restore_expired(str(expires_at) if expires_at is not None else None):
            discard_watchlist_undo(self.backend, "job", self.user_id, job_id, row)
            raise KeyError("job_restore_expired")

        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            payload = None
        if not isinstance(payload, dict):
            discard_watchlist_undo(self.backend, "job", self.user_id, job_id, row)
            raise KeyError("job_restore_invalid_payload")

        name = str(payload.get("name") or "").strip()
        if not name:
            discard_watchlist_undo(self.backend, "job", self.user_id, job_id, row)
            raise KeyError("job_restore_invalid_payload")

        now = _utcnow_iso()
        created_at = str(payload.get("created_at") or now)

        with self.transaction() as conn:
            if self._is_restore_expired(str(expires_at) if expires_at is not None else None):
                raise KeyError("job_restore_expired")
            try:
                claim_watchlist_undo(self.backend, conn, "job", self.user_id, job_id, row)
            except ValueError as exc:
                raise WatchlistJobIdentityConflictError(str(exc)) from exc
            # Restore can bring legacy reader entries back into scope. Take
            # the same owner lock as a refresh before coalescing its marker.
            next_reader_sequence(self, conn, require_ready=False)
            if self.backend.execute(
                "SELECT id FROM scrape_jobs WHERE id = ? AND user_id = ?", (job_id, self.user_id), connection=conn
            ).first:
                raise ValueError("job_restore_id_conflict")
            scope, _ = self._scope_refs(payload.get("scope_json"), conn, payload.get("scope_refs", {}))
            watchlist_uid = payload.get("watchlist_uid")
            watchlist_id = self.backend.execute(
                "SELECT id FROM watchlists WHERE uid = ? AND user_id = ? AND deleted_at IS NULL",
                (watchlist_uid, self.user_id),
                connection=conn,
            ).scalar
            inserted = self.backend.execute(
                """
                INSERT INTO scrape_jobs (
                    id, user_id, uid, name, description, scope_json, schedule_expr, schedule_timezone,
                    active, max_concurrency, per_host_delay_ms, retry_policy_json, output_prefs_json,
                    job_filters_json, created_at, updated_at, last_run_at, next_run_at, watchlist_id, watchlist_uid,
                    collections_feed_binding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO NOTHING
                """,
                (
                    job_id,
                    self.user_id,
                    payload.get("uid") or str(uuid4()),
                    name,
                    payload.get("description"),
                    scope,
                    payload.get("schedule_expr"),
                    payload.get("schedule_timezone"),
                    1 if bool(payload.get("active", True)) else 0,
                    payload.get("max_concurrency"),
                    payload.get("per_host_delay_ms"),
                    payload.get("retry_policy_json"),
                    payload.get("output_prefs_json"),
                    payload.get("job_filters_json"),
                    created_at,
                    now,
                    payload.get("last_run_at"),
                    payload.get("next_run_at"),
                    watchlist_id,
                    watchlist_uid if watchlist_id else None,
                    payload.get("collections_feed_binding_json"),
                ),
                connection=conn,
            )
            if not inserted.rowcount:
                raise WatchlistJobIdentityConflictError("job_restore_identity_conflict")
            return self.get_job(job_id, connection=conn)

    # ---- Schedule/history helpers ----
    def set_job_schedule_id(
        self, job_id: int, schedule_id: str | None, *, expected_job: JobRow | None = None,
        retire_previous: bool = False,
    ) -> bool:
        where = "id = ? AND user_id = ?"
        params: list[Any] = [schedule_id, job_id, self.user_id]
        if expected_job is not None:
            if expected_job.id != job_id or str(expected_job.user_id) != self.user_id:
                return False
            # Compare the schedule definition atomically. Renaming the monitor
            # advances updated_at without invalidating its prepared cron.
            where += (
                " AND created_at = ? AND active = ? AND COALESCE(wf_schedule_id, '') = ?"
                " AND COALESCE(schedule_expr, '') = ? AND COALESCE(schedule_timezone, '') = ?"
            )
            params.extend([
                expected_job.created_at, expected_job.active, expected_job.wf_schedule_id or "",
                expected_job.schedule_expr or "", expected_job.schedule_timezone or "",
            ])
        if schedule_id is not None:
            where += " AND NULLIF(TRIM(schedule_expr), '') IS NOT NULL"
        retired_id = (
            expected_job.wf_schedule_id if retire_previous and expected_job and schedule_id else None
        )
        if retired_id == schedule_id:
            retired_id = None
        with (self.transaction() if retired_id else contextlib.nullcontext()) as conn:
            result = self.backend.execute(
                f"UPDATE scrape_jobs SET wf_schedule_id = ? WHERE {where}",  # nosec B608
                tuple(params), connection=conn,
            )
            if result.rowcount and retired_id:
                self._record_job_schedule_retirement(job_id, retired_id, connection=conn)
            return bool(result.rowcount)

    def _record_job_schedule_retirement(self, job_id: int, schedule_id: str, *, connection: Any) -> None:
        self.backend.execute(
            """INSERT INTO watchlist_schedule_retirements (user_id, job_id, schedule_id)
               VALUES (?, ?, ?) ON CONFLICT (user_id, job_id, schedule_id) DO NOTHING""",
            (self.user_id, job_id, schedule_id), connection=connection,
        )

    def list_retired_job_schedule_ids(self, job_id: int) -> list[str]:
        rows = self.backend.execute(
            """SELECT schedule_id FROM watchlist_schedule_retirements
               WHERE user_id = ? AND job_id = ? ORDER BY schedule_id""",
            (self.user_id, job_id),
        ).rows
        return [str(row["schedule_id"]) for row in rows]

    def list_schedule_retirements(self) -> list[tuple[int, str]]:
        rows = self.backend.execute(
            """SELECT job_id, schedule_id FROM watchlist_schedule_retirements
               WHERE user_id = ? ORDER BY job_id, schedule_id""",
            (self.user_id,),
        ).rows
        return [(int(row["job_id"]), str(row["schedule_id"])) for row in rows]

    def has_job_schedule(self, job_id: int, schedule_id: str) -> bool:
        return self.backend.execute(
            "SELECT 1 FROM scrape_jobs WHERE id = ? AND user_id = ? AND wf_schedule_id = ?",
            (job_id, self.user_id, schedule_id),
        ).first is not None

    def acknowledge_job_schedule_retirement(self, job_id: int, schedule_id: str) -> None:
        self.backend.execute(
            """DELETE FROM watchlist_schedule_retirements
               WHERE user_id = ? AND job_id = ? AND schedule_id = ?""",
            (self.user_id, job_id, schedule_id),
        )

    def detach_cleared_job_schedule(self, job_id: int, schedule_id: str) -> None:
        self.backend.execute(
            """UPDATE scrape_jobs SET wf_schedule_id = NULL
               WHERE id = ? AND user_id = ? AND wf_schedule_id = ?
                 AND NULLIF(TRIM(schedule_expr), '') IS NULL""",
            (job_id, self.user_id, schedule_id),
        )

    def set_job_history(
        self, job_id: int, *, last_run_at: str | None = None, next_run_at: str | None = None,
        expected_job: JobRow | None = None,
    ) -> None:
        sets = []
        params: list[Any] = []
        if last_run_at is not None:
            sets.append("last_run_at = ?")
            params.append(last_run_at)
        if next_run_at is not None:
            condition = "NULLIF(TRIM(schedule_expr), '') IS NOT NULL"
            if expected_job is not None:
                condition += " AND updated_at = ? AND COALESCE(wf_schedule_id, '') = ?"
                params.extend([expected_job.updated_at, expected_job.wf_schedule_id or ""])
            sets.append(f"next_run_at = CASE WHEN {condition} THEN ? ELSE next_run_at END")
            params.append(next_run_at)
        if not sets:
            return
        params.extend([job_id, self.user_id])
        self.backend.execute(
            f"UPDATE scrape_jobs SET {', '.join(sets)} WHERE id = ? AND user_id = ?",  # nosec B608
            tuple(params),
        )

    def create_run(self, job_id: int, status: str = "queued", *, monitor_uid: str | None = None) -> RunRow:
        """Bind a run to its monitor and allocate a durable work boundary."""
        from .watchlist_upgrade import require_reviewed

        with self.transaction() as conn:
            require_reviewed(self, conn)
            seq = next_reader_sequence(self, conn, require_ready=False)
            new_id = self.backend.execute(
                """INSERT INTO scrape_runs (job_id, status, started_at, monitor_uid, user_id, started_seq)
                   SELECT id, ?, ?, uid, user_id, ? FROM scrape_jobs
                   WHERE id = ? AND user_id = ? AND uid = COALESCE(?, uid)
                   RETURNING id""",
                (status, _utcnow_iso(), seq, job_id, self.user_id, monitor_uid),
                connection=conn,
            ).scalar
            if new_id is None:
                raise KeyError("job_not_found")
        return self.get_run(new_id)

    def create_scheduled_run(self, job: JobRow) -> RunRow | None:
        """Admit a managed run only if the observed job is still scheduled."""
        from .watchlist_upgrade import require_reviewed

        if not job.wf_schedule_id or not job.schedule_expr:
            return None
        predicate = (
            "id = ? AND user_id = ? AND active = 1 AND wf_schedule_id = ? "
            "AND schedule_expr = ? AND updated_at = ? AND uid = ?"
        )
        expected = (job.id, self.user_id, job.wf_schedule_id, job.schedule_expr, job.updated_at, job.uid)
        now = _utcnow_iso()
        with self.transaction() as conn:
            require_reviewed(self, conn)
            seq = next_reader_sequence(self, conn, require_ready=False)
            if self.backend.backend_type == BackendType.POSTGRESQL:
                # Serialize admission with updates to the owner job row.
                owned = self.backend.execute(
                    f"SELECT id FROM scrape_jobs WHERE {predicate} FOR UPDATE",  # nosec B608
                    expected,
                    connection=conn,
                ).first
                if not owned:
                    return None
                res = self._execute_insert(
                    """INSERT INTO scrape_runs (job_id, status, started_at, monitor_uid, user_id, started_seq)
                       VALUES (?, 'running', ?, ?, ?, ?)""",
                    (job.id, now, job.uid, self.user_id, seq),
                    connection=conn,
                )
            else:
                res = self._execute_insert(
                    f"""INSERT INTO scrape_runs (job_id, status, started_at, monitor_uid, user_id, started_seq)
                        SELECT id, 'running', ?, uid, user_id, ? FROM scrape_jobs WHERE {predicate}""",  # nosec B608
                    (now, seq, *expected),
                    connection=conn,
                )
                if res.rowcount == 0:
                    return None
            new_id = self._extract_lastrowid(res)
            if not new_id:
                raise RuntimeError("failed_to_create_run")
        return self.get_run(new_id)

    def get_run(self, run_id: int, *, connection: Any = None, for_update: bool = False) -> RunRow:
        query = """
            SELECT sr.id, sr.job_id, sr.status, sr.started_at, sr.finished_at, sr.stats_json, sr.error_msg, sr.log_path
            FROM scrape_runs sr
            JOIN scrape_jobs sj ON sj.id = sr.job_id AND sj.uid = sr.monitor_uid AND sj.user_id = sr.user_id
            WHERE sr.id = ? AND sj.user_id = ?
        """
        if for_update and self.backend.backend_type == BackendType.POSTGRESQL:
            query += " FOR UPDATE OF sr"
        row = self.backend.execute(query, (run_id, self.user_id), connection=connection).first
        if not row:
            raise KeyError("run_not_found")
        return RunRow(**row)

    def list_runs_for_job(
        self,
        job_id: int,
        limit: int,
        offset: int,
        *,
        watchlist_id: int | None = None,
        status: str | Iterable[str] | None = None,
    ) -> tuple[list[RunRow], int]:
        where = ["sr.job_id = ?", "sj.user_id = ?"]
        params: list[Any] = [job_id, self.user_id]
        if watchlist_id is not None:
            where.append("sj.watchlist_id = ?")
            params.append(int(watchlist_id))
        statuses = _normalize_run_status_filter(status)
        if statuses:
            marks = ",".join("?" for _ in statuses)
            where.append(f"LOWER(COALESCE(sr.status, '')) IN ({marks})")  # nosec B608
            params.extend(statuses)
        where_sql = " AND ".join(where)
        total = int(
            self.backend.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM scrape_runs sr
                JOIN scrape_jobs sj ON sj.id = sr.job_id AND sj.uid = sr.monitor_uid AND sj.user_id = sr.user_id
                WHERE {where_sql}
                """,  # nosec B608
                tuple(params),
            ).scalar
            or 0
        )
        rows = self.backend.execute(
            f"""
            SELECT sr.id, sr.job_id, sr.status, sr.started_at, sr.finished_at, sr.stats_json, sr.error_msg, sr.log_path
            FROM scrape_runs sr
            JOIN scrape_jobs sj ON sj.id = sr.job_id AND sj.uid = sr.monitor_uid AND sj.user_id = sr.user_id
            WHERE {where_sql}
            ORDER BY sr.id DESC
            LIMIT ? OFFSET ?
            """,  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        return [RunRow(**r) for r in rows], total

    def list_runs(
        self,
        q: str | None,
        limit: int,
        offset: int,
        watchlist_id: int | None = None,
        status: str | Iterable[str] | None = None,
    ) -> tuple[list[RunRow], int]:
        """List runs across all jobs for this user.

        Optional q filters by job name/description, run status, or run id (text match).
        Optional status filters by exact run status or comma-separated statuses.
        """
        where = ["j.user_id = ?"]
        params: list[Any] = [self.user_id]
        if q:
            like = f"%{q}%"
            # Match job name/description or run status/id (text)
            where.append("(j.name LIKE ? OR j.description LIKE ? OR sr.status LIKE ? OR CAST(sr.id AS TEXT) LIKE ?)")
            params.extend([like, like, like, like])
        if watchlist_id is not None:
            where.append("j.watchlist_id = ?")
            params.append(int(watchlist_id))
        statuses = _normalize_run_status_filter(status)
        if statuses:
            marks = ",".join("?" for _ in statuses)
            where.append(f"LOWER(COALESCE(sr.status, '')) IN ({marks})")  # nosec B608
            params.extend(statuses)
        where_sql = " AND ".join(where)
        total = int(
            self.backend.execute(
                f"SELECT COUNT(*) AS cnt FROM scrape_runs sr JOIN scrape_jobs j ON j.id = sr.job_id AND j.uid = sr.monitor_uid AND j.user_id = sr.user_id WHERE {where_sql}",  # nosec B608
                tuple(params),
            ).scalar or 0
        )
        rows = self.backend.execute(
            """
            SELECT sr.id, sr.job_id, sr.status, sr.started_at, sr.finished_at, sr.stats_json, sr.error_msg, sr.log_path
            FROM scrape_runs sr JOIN scrape_jobs j ON j.id = sr.job_id AND j.uid = sr.monitor_uid AND j.user_id = sr.user_id
            WHERE {where_sql}
            ORDER BY sr.id DESC
            LIMIT ? OFFSET ?
            """.format_map(locals()),  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        return [RunRow(**r) for r in rows], total

    def _count_source_error_runs_batched(
        self,
        run_where_sql: str,
        run_params: list[Any],
        *,
        batch_size: int = 1000,
    ) -> int:
        """Count all scoped runs reporting source errors via keyset-batched JSON inspection."""
        source_error_runs = 0
        last_seen_id: int | None = None
        safe_batch = max(1, int(batch_size))
        while True:
            batch_where = [
                run_where_sql,
                "sr.stats_json IS NOT NULL",
                "(LOWER(sr.stats_json) LIKE '%\"source_errors\"%' OR LOWER(sr.stats_json) LIKE '%error%' OR LOWER(sr.stats_json) LIKE '%partial:%')",
            ]
            batch_params = list(run_params)
            if last_seen_id is not None:
                batch_where.append("sr.id > ?")
                batch_params.append(last_seen_id)
            batch_rows = self.backend.execute(
                f"""
                SELECT sr.id, sr.stats_json
                FROM scrape_runs sr
                JOIN scrape_jobs j ON j.id = sr.job_id
                WHERE {' AND '.join(batch_where)}
                ORDER BY sr.id ASC
                LIMIT ?
                """,  # nosec B608
                tuple(batch_params + [safe_batch]),
            ).rows
            if not batch_rows:
                break
            for row in batch_rows:
                raw_stats = row.get("stats_json")
                if not raw_stats:
                    continue
                try:
                    loaded = json.loads(raw_stats)
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                if isinstance(loaded, dict) and _run_stats_has_source_error(loaded):
                    source_error_runs += 1
            last_seen_id = int(batch_rows[-1]["id"])
            if len(batch_rows) < safe_batch:
                break
        return source_error_runs

    def _count_source_error_runs(self, run_where_sql: str, run_params: list[Any]) -> int:
        """Return an exact count of scoped runs whose stats_json reports source errors."""
        if self.backend.backend_type == BackendType.SQLITE:
            try:
                return int(
                    self.backend.execute(
                        f"""
                        SELECT COUNT(*) AS cnt
                        FROM scrape_runs sr
                        JOIN scrape_jobs j ON j.id = sr.job_id
                        WHERE {run_where_sql}
                          AND sr.stats_json IS NOT NULL
                          AND CASE
                                WHEN json_valid(sr.stats_json) = 1 THEN
                                  CASE
                                    WHEN json_type(sr.stats_json) = 'object' THEN (
                                      (
                                        json_type(sr.stats_json, '$.source_errors') IN ('integer', 'real', 'true')
                                        AND CAST(json_extract(sr.stats_json, '$.source_errors') AS REAL) > 0
                                      )
                                      OR (
                                        json_type(sr.stats_json, '$.source_errors') = 'text'
                                        AND TRIM(json_extract(sr.stats_json, '$.source_errors')) <> ''
                                        AND TRIM(json_extract(sr.stats_json, '$.source_errors')) NOT GLOB '*[^0-9.+eE-]*'
                                        AND CAST(TRIM(json_extract(sr.stats_json, '$.source_errors')) AS REAL) > 0
                                      )
                                      OR (
                                        json_type(sr.stats_json, '$.source_statuses') = 'array'
                                        AND EXISTS (
                                          SELECT 1
                                          FROM json_each(sr.stats_json, '$.source_statuses') se
                                          WHERE se.type = 'object'
                                            AND (
                                              LOWER(TRIM(COALESCE(CAST(json_extract(se.value, '$.status') AS TEXT), ''))) LIKE 'error%'
                                              OR LOWER(TRIM(COALESCE(CAST(json_extract(se.value, '$.status') AS TEXT), ''))) LIKE 'partial:%'
                                            )
                                        )
                                      )
                                    )
                                    ELSE 0
                                  END
                                ELSE 0
                              END = 1
                        """,  # nosec B608
                        tuple(run_params),
                    ).scalar
                    or 0
                )
            except (_DatabaseError, sqlite3.OperationalError) as exc:
                logger.warning(
                    "Falling back to batched source_error_runs count after SQLite JSON error: {}",
                    exc,
                )
        return self._count_source_error_runs_batched(run_where_sql, run_params)

    @staticmethod
    def _summarize_source_health(src_rows: list[dict[str, Any]]) -> dict[str, int]:
        sources_summary = {
            "total": 0,
            "active": 0,
            "healthy": 0,
            "degraded": 0,
            "paused": 0,
            "inactive": 0,
            "unknown": 0,
        }
        for row in src_rows:
            cnt = int(row.get("cnt") or 0)
            is_active = bool(row.get("active"))
            has_errors = bool(row.get("has_errors"))
            is_deferred = bool(row.get("is_deferred"))
            normalized = _normalize_overview_source_status(row.get("status"))
            is_quiet_deferral = (
                not has_errors
                and (
                    normalized.startswith("not modified")
                    or normalized.startswith("304")
                    or normalized == "deferred"
                )
            )
            sources_summary["total"] += cnt
            if is_active:
                sources_summary["active"] += cnt
            if normalized.startswith("paused"):
                sources_summary["paused"] += cnt
            elif not is_active:
                sources_summary["inactive"] += cnt
            elif is_quiet_deferral:
                sources_summary["healthy"] += cnt
            elif (
                has_errors
                or is_deferred
                or normalized.startswith("error")
                or normalized.startswith("partial")
                or normalized in _OVERVIEW_DEGRADED_SOURCE_STATUSES
            ):
                sources_summary["degraded"] += cnt
            elif not normalized:
                sources_summary["unknown"] += cnt
            elif (
                normalized.startswith("not modified")
                or normalized.startswith("304")
                or normalized in _OVERVIEW_HEALTHY_SOURCE_STATUSES
            ):
                sources_summary["healthy"] += cnt
            else:
                sources_summary["unknown"] += cnt
        return sources_summary

    def get_overview_summary(self, watchlist_id: int | None = None) -> dict[str, Any]:
        """Return server-aggregated source, job, run, alert, and unread-item counts."""
        wl_id = int(watchlist_id) if watchlist_id is not None else None

        # 1. Sources grouped by (active, status, has_errors, is_deferred) — ADR-116 checks paused before inactive.
        now_iso = _utcnow_iso()
        src_where = ["s.user_id = ?"]
        src_params: list[Any] = [self.user_id]
        if wl_id is not None:
            src_where.append(
                "EXISTS (SELECT 1 FROM reader_watchlist_sources ws WHERE ws.source_id = s.id AND ws.watchlist_id = ?)"
            )
            src_params.append(wl_id)
        src_where_sql = " AND ".join(src_where)
        src_rows = self.backend.execute(
            f"""
            SELECT s.active,
                   s.status,
                   CASE WHEN COALESCE(s.consec_errors, 0) > 0 THEN 1 ELSE 0 END AS has_errors,
                   CASE WHEN s.defer_until IS NOT NULL AND s.defer_until > ? THEN 1 ELSE 0 END AS is_deferred,
                   COUNT(*) AS cnt
            FROM sources s
            WHERE {src_where_sql}
            GROUP BY s.active, s.status, has_errors, is_deferred
            """,  # nosec B608
            (now_iso, *src_params),
        ).rows
        sources_summary = self._summarize_source_health(src_rows)

        paused_source_rows = self.backend.execute(
            f"""
            SELECT s.id, s.name, s.url, s.source_type, s.active, s.status,
                   COALESCE(s.consec_errors, 0) AS consec_errors,
                   s.last_scraped_at, s.updated_at
            FROM sources s
            WHERE {src_where_sql}
              AND LOWER(COALESCE(s.status, '')) LIKE 'paused%'
            ORDER BY COALESCE(s.updated_at, s.created_at) DESC, s.id DESC
            LIMIT 10
            """,  # nosec B608
            tuple(src_params),
        ).rows
        paused_sources = [
            {
                "id": int(row["id"]),
                "name": str(row.get("name") or ""),
                "url": str(row.get("url") or ""),
                "source_type": str(row.get("source_type") or "rss"),
                "active": bool(row.get("active")),
                "status": row.get("status"),
                "consec_errors": int(row.get("consec_errors") or 0),
                "last_scraped_at": row.get("last_scraped_at"),
                "updated_at": row.get("updated_at"),
            }
            for row in paused_source_rows
        ]

        # 2. Jobs summary
        job_where = ["user_id = ?"]
        job_params: list[Any] = [self.user_id]
        if wl_id is not None:
            job_where.append("watchlist_id = ?")
            job_params.append(wl_id)
        job_rows = self.backend.execute(
            f"""
            SELECT id, name, active, schedule_expr, schedule_timezone, wf_schedule_id, next_run_at
            FROM scrape_jobs
            WHERE {' AND '.join(job_where)}
            ORDER BY id ASC
            """,  # nosec B608
            tuple(job_params),
        ).rows
        jobs_total = 0
        jobs_active = 0
        jobs_without_schedule = 0
        earliest_dt: datetime | None = None
        earliest_iso: str | None = None
        earliest_job: dict[str, Any] | None = None
        first_active_job: dict[str, Any] | None = None
        for row in job_rows:
            jobs_total += 1
            if not bool(row.get("active")):
                continue
            jobs_active += 1
            job_entry = {
                "id": int(row["id"]),
                "name": str(row.get("name") or "") or None,
                "next_run_at": str(row["next_run_at"]) if row.get("next_run_at") else None,
                "timezone": str(row.get("schedule_timezone") or "UTC").strip() or "UTC",
            }
            if first_active_job is None:
                first_active_job = job_entry
            has_schedule = bool(
                str(row.get("schedule_expr") or "").strip()
                or str(row.get("wf_schedule_id") or "").strip()
            )
            next_run_raw = row.get("next_run_at")
            next_dt = _parse_iso_timestamp_utc(next_run_raw)
            if has_schedule and next_dt is None:
                jobs_without_schedule += 1
            if next_dt is not None and (earliest_dt is None or next_dt < earliest_dt):
                earliest_dt = next_dt
                earliest_iso = str(next_run_raw)
                earliest_job = job_entry
        jobs_summary = {
            "total": jobs_total,
            "active": jobs_active,
            "without_schedule": jobs_without_schedule,
            "next_run_at": earliest_iso,
            "next_active_job": earliest_job or first_active_job,
        }

        # 3. Runs summary + recent problem runs (failed + partial, up to 10)
        run_where = ["j.user_id = ?"]
        run_params: list[Any] = [self.user_id]
        if wl_id is not None:
            run_where.append("j.watchlist_id = ?")
            run_params.append(wl_id)
        run_where_sql = " AND ".join(run_where)
        run_status_rows = self.backend.execute(
            f"""
            SELECT LOWER(COALESCE(sr.status, '')) AS status_norm, COUNT(*) AS cnt
            FROM scrape_runs sr
            JOIN scrape_jobs j ON j.id = sr.job_id
            WHERE {run_where_sql}
            GROUP BY LOWER(COALESCE(sr.status, ''))
            """,  # nosec B608
            tuple(run_params),
        ).rows
        runs_total = 0
        runs_running = 0
        runs_pending = 0
        runs_succeeded = 0
        runs_failed = 0
        runs_partial = 0
        for row in run_status_rows:
            cnt = int(row.get("cnt") or 0)
            status_norm = str(row.get("status_norm") or "")
            runs_total += cnt
            if status_norm == "running":
                runs_running += cnt
            elif status_norm in {"pending", "queued"}:
                runs_pending += cnt
            elif status_norm in {"succeeded", "completed", "done"}:
                runs_succeeded += cnt
            elif status_norm == "failed":
                runs_failed += cnt
            elif status_norm == "partial":
                runs_partial += cnt

        # Compute recent health window over the 10 most recent runs so historical resolved
        # partial/failed runs do not permanently keep Overview health degraded.
        latest_run_rows = self.backend.execute(
            f"""
            SELECT LOWER(COALESCE(sr.status, '')) AS status_norm, sr.stats_json
            FROM scrape_runs sr
            JOIN scrape_jobs j ON j.id = sr.job_id
            WHERE {run_where_sql}
            ORDER BY sr.id DESC
            LIMIT 10
            """,  # nosec B608
            tuple(run_params),
        ).rows
        recent_failed = 0
        recent_partial = 0
        recent_source_error_runs = 0
        for row in latest_run_rows:
            st = str(row.get("status_norm") or "")
            if st == "failed":
                recent_failed += 1
            elif st == "partial":
                recent_partial += 1
            raw_stats = row.get("stats_json")
            if raw_stats:
                try:
                    loaded = json.loads(raw_stats)
                except (TypeError, ValueError, json.JSONDecodeError):
                    loaded = None
                if isinstance(loaded, dict) and _run_stats_has_source_error(loaded):
                    recent_source_error_runs += 1

        problem_rows = self.backend.execute(
            f"""
            SELECT sr.id, sr.job_id, j.name AS job_name, sr.status, sr.started_at, sr.finished_at,
                   sr.stats_json, sr.error_msg
            FROM scrape_runs sr
            JOIN scrape_jobs j ON j.id = sr.job_id
            WHERE {run_where_sql}
              AND LOWER(COALESCE(sr.status, '')) IN ('failed', 'partial')
            ORDER BY sr.id DESC
            LIMIT 10
            """,  # nosec B608
            tuple(run_params),
        ).rows
        recent_problem_runs: list[dict[str, Any]] = []
        for row in problem_rows:
            parsed_stats: dict[str, Any] | None = None
            raw_stats = row.get("stats_json")
            if raw_stats:
                try:
                    loaded = json.loads(raw_stats)
                    if isinstance(loaded, dict):
                        parsed_stats = loaded
                except (TypeError, ValueError, json.JSONDecodeError):
                    parsed_stats = None
            recent_problem_runs.append(
                {
                    "id": int(row["id"]),
                    "job_id": int(row["job_id"]),
                    "job_name": row.get("job_name"),
                    "status": str(row.get("status") or ""),
                    "started_at": row.get("started_at"),
                    "finished_at": row.get("finished_at"),
                    "stats": parsed_stats,
                    "error_msg": row.get("error_msg"),
                }
            )

        # Count all scoped runs whose stats report source errors without truncation.
        source_error_runs = self._count_source_error_runs(run_where_sql, run_params)

        runs_summary = {
            "total": runs_total,
            "running": runs_running,
            "pending": runs_pending,
            "succeeded": runs_succeeded,
            "failed": runs_failed,
            "partial": runs_partial,
            "recent_failed": recent_failed,
            "recent_partial": recent_partial,
            "recent_source_error_runs": recent_source_error_runs,
            "source_error_runs": source_error_runs,
            "recent_problem_runs": recent_problem_runs,
        }

        # 4. Unread content alerts
        alert_where = ["user_id = ?", "status = 'unread'"]
        alert_params: list[Any] = [self.user_id]
        if wl_id is not None:
            alert_where.append("watchlist_id = ?")
            alert_params.append(wl_id)
        unread_alerts = int(
            self.backend.execute(
                f"SELECT COUNT(*) AS cnt FROM watchlist_content_alerts WHERE {' AND '.join(alert_where)}",  # nosec B608
                tuple(alert_params),
            ).scalar
            or 0
        )

        # Use the same owner, source and delivery filters as the reader.
        _, unread_items = self.list_items(watchlist_id=wl_id, is_read=False, limit=0)

        return {
            "watchlist_id": wl_id,
            "sources": sources_summary,
            "paused_sources": paused_sources,
            "jobs": jobs_summary,
            "runs": runs_summary,
            "alerts": {"unread": unread_alerts},
            "items": {"unread": unread_items},
        }

    # ------------------------
    # Briefing occurrences
    # ------------------------
    def create_or_get_briefing_occurrence(
        self,
        *,
        run_id: int,
        occurrence_key: str,
        contract_json: str,
    ) -> BriefingOccurrenceRow:
        """Create one logical occurrence for an owned run or return its existing row."""
        run = self.get_run(run_id)
        now = _utcnow_iso()
        self.backend.execute(
            """
            INSERT INTO watchlist_briefing_occurrences (
                user_id, job_id, run_id, occurrence_key, contract_json, stages_json,
                artifact_status, delivery_status, selected_count, omitted_count,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id, occurrence_key) DO NOTHING
            """,
            (
                self.user_id,
                run.job_id,
                run.id,
                occurrence_key,
                contract_json,
                "{}",
                "running",
                "waiting_for_artifacts",
                0,
                0,
                now,
                now,
            ),
        )
        row = self.backend.execute(
            "SELECT * FROM watchlist_briefing_occurrences WHERE user_id = ? AND occurrence_key = ?",
            (self.user_id, occurrence_key),
        ).first
        if not row:
            raise RuntimeError("failed_to_create_briefing_occurrence")
        return BriefingOccurrenceRow(**row)

    def get_briefing_occurrence(self, occurrence_id: int) -> BriefingOccurrenceRow:
        """Return an occurrence owned by the current user."""
        row = self.backend.execute(
            "SELECT * FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?",
            (occurrence_id, self.user_id),
        ).first
        if not row:
            raise KeyError("briefing_occurrence_not_found")
        return BriefingOccurrenceRow(**row)

    def get_latest_briefing_occurrence(self, job_id: int) -> BriefingOccurrenceRow:
        """Return the newest occurrence for an owned job."""
        row = self.backend.execute(
            """
            SELECT * FROM watchlist_briefing_occurrences
            WHERE user_id = ? AND job_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (self.user_id, job_id),
        ).first
        if not row:
            raise KeyError("briefing_occurrence_not_found")
        return BriefingOccurrenceRow(**row)

    def get_briefing_occurrence_for_run(self, run_id: int) -> BriefingOccurrenceRow:
        """Return the exact occurrence for an owned run."""
        row = self.backend.execute(
            """
            SELECT * FROM watchlist_briefing_occurrences
            WHERE user_id = ? AND run_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 1
            """,
            (self.user_id, run_id),
        ).first
        if not row:
            raise KeyError("briefing_occurrence_not_found")
        return BriefingOccurrenceRow(**row)

    def get_latest_briefing_occurrence_for_watchlist(
        self,
        watchlist_id: int | None = None,
    ) -> BriefingOccurrenceRow:
        """Return the newest owned occurrence, optionally scoped to one watchlist."""
        if watchlist_id is None:
            row = self.backend.execute(
                """
                SELECT occurrence.* FROM watchlist_briefing_occurrences AS occurrence
                JOIN scrape_jobs AS job ON job.id = occurrence.job_id AND job.user_id = occurrence.user_id
                WHERE occurrence.user_id = ?
                ORDER BY occurrence.created_at DESC, occurrence.id DESC
                LIMIT 1
                """,
                (self.user_id,),
            ).first
        else:
            self.get_watchlist(int(watchlist_id))
            row = self.backend.execute(
                """
                SELECT occurrence.* FROM watchlist_briefing_occurrences AS occurrence
                JOIN scrape_jobs AS job ON job.id = occurrence.job_id AND job.user_id = occurrence.user_id
                WHERE occurrence.user_id = ? AND job.watchlist_id = ?
                ORDER BY occurrence.created_at DESC, occurrence.id DESC
                LIMIT 1
                """,
                (self.user_id, int(watchlist_id)),
            ).first
        if not row:
            raise KeyError("briefing_occurrence_not_found")
        return BriefingOccurrenceRow(**row)

    def update_briefing_occurrence(
        self,
        occurrence_id: int,
        *,
        stages: dict[str, Any] | None = None,
        artifact_status: str | None = None,
        delivery_status: str | None = None,
        output_id: int | None | object = _BRIEFING_OCCURRENCE_FIELD_OMITTED,
        audio_task_id: str | None | object = _BRIEFING_OCCURRENCE_FIELD_OMITTED,
        delivery_task_id: str | None | object = _BRIEFING_OCCURRENCE_FIELD_OMITTED,
        selected_count: int | None = None,
        omitted_count: int | None = None,
    ) -> BriefingOccurrenceRow:
        """Update the explicitly supported mutable fields on an owned occurrence."""
        if artifact_status is not None and artifact_status not in _VALID_BRIEFING_ARTIFACT_STATUSES:
            raise ValueError("invalid_briefing_artifact_status")
        if delivery_status is not None and delivery_status not in _VALID_BRIEFING_DELIVERY_STATUSES:
            raise ValueError("invalid_briefing_delivery_status")
        if selected_count is not None and selected_count < 0:
            raise ValueError("selected_count_must_be_non_negative")
        if omitted_count is not None and omitted_count < 0:
            raise ValueError("omitted_count_must_be_non_negative")
        fields: list[str] = []
        params: list[Any] = []
        updates = (
            ("stages_json", json.dumps(stages) if stages is not None else None),
            ("artifact_status", artifact_status),
            ("delivery_status", delivery_status),
            ("selected_count", selected_count),
            ("omitted_count", omitted_count),
        )
        for column, value in updates:
            if value is not None:
                fields.append(f"{column} = ?")
                params.append(value)
        nullable_updates = (
            ("output_id", output_id),
            ("audio_task_id", audio_task_id),
            ("delivery_task_id", delivery_task_id),
        )
        for column, value in nullable_updates:
            if value is not _BRIEFING_OCCURRENCE_FIELD_OMITTED:
                fields.append(f"{column} = ?")
                params.append(value)
        if not fields:
            return self.get_briefing_occurrence(occurrence_id)
        fields.append("updated_at = ?")
        params.extend((_utcnow_iso(), occurrence_id, self.user_id))
        self.backend.execute(
            f"UPDATE watchlist_briefing_occurrences SET {', '.join(fields)} "  # nosec B608
            "WHERE id = ? AND user_id = ?",
            tuple(params),
        )
        return self.get_briefing_occurrence(occurrence_id)

    def claim_briefing_attempt(
        self,
        *,
        occurrence_id: int,
        artifact_version: int,
        adapter: str,
        requested_stage: str | None = None,
        allow_retry: bool = False,
    ) -> BriefingAttemptRow:
        """Atomically create or reuse the current adapter attempt intent."""
        normalized_adapter = str(adapter).strip().lower()
        if normalized_adapter not in _VALID_BRIEFING_ATTEMPT_ADAPTERS:
            raise ValueError("invalid_briefing_attempt_adapter")
        version = int(artifact_version)
        if version < 1:
            raise ValueError("invalid_briefing_artifact_version")
        now = _utcnow_iso()
        with self.transaction() as conn:
            occurrence_query = (
                "SELECT id FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?"
            )
            if self.backend.backend_type == BackendType.POSTGRESQL:
                occurrence_query += " FOR UPDATE"
            owned = self.backend.execute(
                occurrence_query,
                (int(occurrence_id), self.user_id),
                connection=conn,
            ).first
            if not owned:
                raise KeyError("briefing_occurrence_not_found")
            latest_query = """
                SELECT * FROM watchlist_briefing_attempts
                WHERE user_id = ? AND occurrence_id = ? AND artifact_version = ? AND adapter = ?
                ORDER BY attempt DESC
                LIMIT 1
            """
            if self.backend.backend_type == BackendType.POSTGRESQL:
                latest_query += " FOR UPDATE"
            latest = self.backend.execute(
                latest_query,
                (self.user_id, int(occurrence_id), version, normalized_adapter),
                connection=conn,
            ).first
            if latest and (
                str(latest["state"]) == "successful"
                or str(latest["state"]) in _ACTIVE_BRIEFING_ATTEMPT_STATES
                or not allow_retry
            ):
                return BriefingAttemptRow(**latest)
            attempt = int(latest["attempt"]) + 1 if latest else 1
            self.backend.execute(
                """
                INSERT INTO watchlist_briefing_attempts (
                    user_id, occurrence_id, artifact_version, adapter, attempt, state,
                    requested_stage, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.user_id,
                    int(occurrence_id),
                    version,
                    normalized_adapter,
                    attempt,
                    "intent",
                    requested_stage,
                    now,
                    now,
                ),
                connection=conn,
            )
            row = self.backend.execute(
                """
                SELECT * FROM watchlist_briefing_attempts
                WHERE user_id = ? AND occurrence_id = ? AND artifact_version = ?
                    AND adapter = ? AND attempt = ?
                """,
                (self.user_id, int(occurrence_id), version, normalized_adapter, attempt),
                connection=conn,
            ).first
            if not row:
                raise RuntimeError("failed_to_claim_briefing_attempt")
            return BriefingAttemptRow(**row)

    def get_latest_briefing_attempt(
        self,
        *,
        occurrence_id: int,
        artifact_version: int,
        adapter: str,
    ) -> BriefingAttemptRow | None:
        """Return the newest owned attempt for one logical adapter artifact."""
        row = self.backend.execute(
            """
            SELECT * FROM watchlist_briefing_attempts
            WHERE user_id = ? AND occurrence_id = ? AND artifact_version = ? AND adapter = ?
            ORDER BY attempt DESC
            LIMIT 1
            """,
            (self.user_id, int(occurrence_id), int(artifact_version), str(adapter).strip().lower()),
        ).first
        return BriefingAttemptRow(**row) if row else None

    def get_briefing_attempt(self, attempt_id: int) -> BriefingAttemptRow:
        """Return one owned durable adapter attempt."""
        row = self.backend.execute(
            "SELECT * FROM watchlist_briefing_attempts WHERE id = ? AND user_id = ?",
            (int(attempt_id), self.user_id),
        ).first
        if not row:
            raise KeyError("briefing_attempt_not_found")
        return BriefingAttemptRow(**row)

    def bind_briefing_attempt_scheduler_task(
        self,
        attempt_id: int,
        *,
        scheduler_task_id: str,
        request_id: str,
    ) -> BriefingAttemptRow:
        """Bind submission identifiers without changing a concurrently terminal state."""
        self.backend.execute(
            """
            UPDATE watchlist_briefing_attempts
            SET scheduler_task_id = COALESCE(scheduler_task_id, ?),
                request_id = COALESCE(request_id, ?), updated_at = ?
            WHERE id = ? AND user_id = ?
            """,
            (str(scheduler_task_id), str(request_id), _utcnow_iso(), int(attempt_id), self.user_id),
        )
        return self.get_briefing_attempt(int(attempt_id))

    def transition_briefing_attempt(
        self,
        attempt_id: int,
        *,
        expected_states: set[str],
        state: str,
        scheduler_task_id: str | None = None,
        request_id: str | None = None,
        workflow_run_id: str | None = None,
        artifact_id: str | None = None,
        code: str | None = None,
    ) -> BriefingAttemptRow | None:
        """CAS one attempt transition; return ``None`` when another worker won."""
        normalized_state = str(state).strip().lower()
        normalized_expected = {str(value).strip().lower() for value in expected_states}
        if normalized_state not in _VALID_BRIEFING_ATTEMPT_STATES:
            raise ValueError("invalid_briefing_attempt_state")
        if not normalized_expected or not normalized_expected.issubset(_VALID_BRIEFING_ATTEMPT_STATES):
            raise ValueError("invalid_briefing_attempt_expected_states")
        optional_values = {
            "scheduler_task_id": scheduler_task_id,
            "request_id": request_id,
            "workflow_run_id": workflow_run_id,
            "artifact_id": artifact_id,
            "code": code,
        }
        fields = ["state = ?", "updated_at = ?"]
        params: list[Any] = [normalized_state, _utcnow_iso()]
        for column, value in optional_values.items():
            if value is not None:
                fields.append(f"{column} = ?")
                params.append(str(value))
        placeholders = ", ".join("?" for _ in normalized_expected)
        params.extend((int(attempt_id), self.user_id, *sorted(normalized_expected)))
        result = self.backend.execute(
            f"UPDATE watchlist_briefing_attempts SET {', '.join(fields)} "  # nosec B608
            f"WHERE id = ? AND user_id = ? AND state IN ({placeholders})",  # nosec B608
            tuple(params),
        )
        if int(result.rowcount or 0) != 1:
            return None
        row = self.backend.execute(
            "SELECT * FROM watchlist_briefing_attempts WHERE id = ? AND user_id = ?",
            (int(attempt_id), self.user_id),
        ).first
        return BriefingAttemptRow(**row) if row else None

    def finalize_briefing_attempt(
        self,
        attempt_id: int,
        *,
        expected_states: set[str],
        state: str,
        stage_updates: dict[str, Any],
        artifact_status: str | None = None,
        delivery_status: str | None = None,
        configured_delivery_adapters: set[str] | None = None,
        workflow_run_id: str | None = None,
        artifact_id: str | None = None,
        code: str | None = None,
    ) -> BriefingOccurrenceRow | None:
        """Atomically finalize the latest attempt and merge its occurrence stages."""
        normalized_state = str(state).strip().lower()
        normalized_expected = {str(value).strip().lower() for value in expected_states}
        if normalized_state not in _VALID_BRIEFING_ATTEMPT_STATES:
            raise ValueError("invalid_briefing_attempt_state")
        if not normalized_expected or not normalized_expected.issubset(_VALID_BRIEFING_ATTEMPT_STATES):
            raise ValueError("invalid_briefing_attempt_expected_states")
        if artifact_status is not None and artifact_status not in _VALID_BRIEFING_ARTIFACT_STATUSES:
            raise ValueError("invalid_briefing_artifact_status")
        if delivery_status is not None and delivery_status not in _VALID_BRIEFING_DELIVERY_STATUSES:
            raise ValueError("invalid_briefing_delivery_status")
        identity = self.backend.execute(
            "SELECT * FROM watchlist_briefing_attempts WHERE id = ? AND user_id = ?",
            (int(attempt_id), self.user_id),
        ).first
        if not identity:
            raise KeyError("briefing_attempt_not_found")
        occurrence_id = int(identity["occurrence_id"])
        artifact_version = int(identity["artifact_version"])
        adapter = str(identity["adapter"])
        now = _utcnow_iso()
        with self.transaction() as conn:
            occurrence_query = (
                "SELECT * FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?"
            )
            latest_query = """
                SELECT * FROM watchlist_briefing_attempts
                WHERE user_id = ? AND occurrence_id = ? AND artifact_version = ? AND adapter = ?
                ORDER BY attempt DESC
                LIMIT 1
            """
            if self.backend.backend_type == BackendType.POSTGRESQL:
                occurrence_query += " FOR UPDATE"
                latest_query += " FOR UPDATE"
            occurrence_row = self.backend.execute(
                occurrence_query,
                (occurrence_id, self.user_id),
                connection=conn,
            ).first
            latest = self.backend.execute(
                latest_query,
                (self.user_id, occurrence_id, artifact_version, adapter),
                connection=conn,
            ).first
            if not occurrence_row:
                raise KeyError("briefing_occurrence_not_found")
            if not latest or int(latest["id"]) != int(attempt_id):
                return None
            current_state = str(latest["state"])
            if current_state not in normalized_expected and current_state != normalized_state:
                return None

            attempt_fields = ["state = ?", "updated_at = ?"]
            attempt_params: list[Any] = [normalized_state, now]
            for column, value in (
                ("workflow_run_id", workflow_run_id),
                ("artifact_id", artifact_id),
                ("code", code),
            ):
                if value is not None:
                    attempt_fields.append(f"{column} = ?")
                    attempt_params.append(str(value))
            attempt_params.extend((int(attempt_id), self.user_id))
            self.backend.execute(
                f"UPDATE watchlist_briefing_attempts SET {', '.join(attempt_fields)} "  # nosec B608
                "WHERE id = ? AND user_id = ?",
                tuple(attempt_params),
                connection=conn,
            )

            try:
                stages = json.loads(occurrence_row.get("stages_json") or "{}")
            except (TypeError, ValueError, json.JSONDecodeError):
                stages = {}
            if not isinstance(stages, dict):
                stages = {}
            for name, stage in stage_updates.items():
                if isinstance(stage, dict):
                    stages[str(name)] = stage
            if configured_delivery_adapters is not None:
                delivery_status = aggregate_delivery_status(
                    configured_delivery_adapters,
                    stages,
                )
                stages["deliver"] = aggregate_delivery_stage(
                    delivery_status,
                    finished_at=now,
                )
            occurrence_fields = ["stages_json = ?", "updated_at = ?"]
            occurrence_params: list[Any] = [json.dumps(stages), now]
            if artifact_status is not None:
                occurrence_fields.append("artifact_status = ?")
                occurrence_params.append(artifact_status)
            if delivery_status is not None:
                occurrence_fields.append("delivery_status = ?")
                occurrence_params.append(delivery_status)
            occurrence_params.extend((occurrence_id, self.user_id))
            self.backend.execute(
                f"UPDATE watchlist_briefing_occurrences SET {', '.join(occurrence_fields)} "  # nosec B608
                "WHERE id = ? AND user_id = ?",
                tuple(occurrence_params),
                connection=conn,
            )
            refreshed = self.backend.execute(
                "SELECT * FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?",
                (occurrence_id, self.user_id),
                connection=conn,
            ).first
            return BriefingOccurrenceRow(**refreshed) if refreshed else None

    def update_briefing_occurrence_for_attempt(
        self,
        occurrence_id: int,
        attempt_id: int,
        *,
        expected_attempt_states: set[str],
        stages: dict[str, Any],
        artifact_status: str,
        audio_task_id: str | None,
    ) -> BriefingOccurrenceRow | None:
        """Atomically persist an audio projection only while its attempt remains active."""
        expected = {str(value).strip().lower() for value in expected_attempt_states}
        if not expected or not expected.issubset(_VALID_BRIEFING_ATTEMPT_STATES):
            raise ValueError("invalid_briefing_attempt_expected_states")
        if artifact_status not in _VALID_BRIEFING_ARTIFACT_STATUSES:
            raise ValueError("invalid_briefing_artifact_status")
        with self.transaction() as conn:
            occurrence_query = (
                "SELECT * FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?"
            )
            attempt_query = (
                "SELECT * FROM watchlist_briefing_attempts "
                "WHERE id = ? AND occurrence_id = ? AND user_id = ?"
            )
            if self.backend.backend_type == BackendType.POSTGRESQL:
                occurrence_query += " FOR UPDATE"
                attempt_query += " FOR UPDATE"
            occurrence_row = self.backend.execute(
                occurrence_query,
                (int(occurrence_id), self.user_id),
                connection=conn,
            ).first
            attempt_row = self.backend.execute(
                attempt_query,
                (int(attempt_id), int(occurrence_id), self.user_id),
                connection=conn,
            ).first
            if not occurrence_row:
                raise KeyError("briefing_occurrence_not_found")
            if not attempt_row or str(attempt_row["state"]) not in expected:
                return None
            try:
                latest_stages = json.loads(occurrence_row.get("stages_json") or "{}")
            except (TypeError, ValueError, json.JSONDecodeError):
                latest_stages = {}
            if not isinstance(latest_stages, dict):
                latest_stages = {}
            merged_stages = dict(latest_stages)
            for name, incoming in stages.items():
                if not isinstance(incoming, dict):
                    continue
                existing = latest_stages.get(name)
                if isinstance(existing, dict):
                    existing_attempt = int(existing.get("attempt_count") or 0)
                    incoming_attempt = int(incoming.get("attempt_count") or 0)
                    if (
                        existing.get("status") == "ready"
                        and incoming.get("status") in {"queued", "running"}
                        and existing_attempt >= incoming_attempt
                    ):
                        continue
                    if (
                        str(name).startswith("deliver:")
                        and existing.get("outcome") in {"successful", "unknown"}
                        and existing_attempt >= incoming_attempt
                    ):
                        continue
                merged_stages[name] = incoming
            self.backend.execute(
                """
                UPDATE watchlist_briefing_occurrences
                SET stages_json = ?, artifact_status = ?, audio_task_id = ?, updated_at = ?
                WHERE id = ? AND user_id = ?
                """,
                (
                    json.dumps(merged_stages),
                    artifact_status,
                    audio_task_id,
                    _utcnow_iso(),
                    int(occurrence_id),
                    self.user_id,
                ),
                connection=conn,
            )
            refreshed = self.backend.execute(
                "SELECT * FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?",
                (int(occurrence_id), self.user_id),
                connection=conn,
            ).first
            return BriefingOccurrenceRow(**refreshed) if refreshed else None

    def merge_briefing_occurrence_stages(
        self,
        occurrence_id: int,
        *,
        stage_updates: dict[str, Any],
        delivery_status: str | None = None,
    ) -> BriefingOccurrenceRow:
        """Atomically merge named stage records without replacing sibling adapters."""
        if delivery_status is not None and delivery_status not in _VALID_BRIEFING_DELIVERY_STATUSES:
            raise ValueError("invalid_briefing_delivery_status")
        with self.transaction() as conn:
            query = "SELECT * FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?"
            if self.backend.backend_type == BackendType.POSTGRESQL:
                query += " FOR UPDATE"
            row = self.backend.execute(
                query,
                (int(occurrence_id), self.user_id),
                connection=conn,
            ).first
            if not row:
                raise KeyError("briefing_occurrence_not_found")
            try:
                merged = json.loads(row.get("stages_json") or "{}")
            except (TypeError, ValueError, json.JSONDecodeError):
                merged = {}
            if not isinstance(merged, dict):
                merged = {}
            for name, stage in stage_updates.items():
                if isinstance(stage, dict):
                    merged[str(name)] = stage
            fields = ["stages_json = ?", "updated_at = ?"]
            params: list[Any] = [json.dumps(merged), _utcnow_iso()]
            if delivery_status is not None:
                fields.append("delivery_status = ?")
                params.append(delivery_status)
            params.extend((int(occurrence_id), self.user_id))
            self.backend.execute(
                f"UPDATE watchlist_briefing_occurrences SET {', '.join(fields)} "  # nosec B608
                "WHERE id = ? AND user_id = ?",
                tuple(params),
                connection=conn,
            )
            refreshed = self.backend.execute(
                "SELECT * FROM watchlist_briefing_occurrences WHERE id = ? AND user_id = ?",
                (int(occurrence_id), self.user_id),
                connection=conn,
            ).first
            if not refreshed:
                raise KeyError("briefing_occurrence_not_found")
            return BriefingOccurrenceRow(**refreshed)

    def _require_live_run(
        self,
        conn: Any,
        run_id: int,
        *,
        job_id: int | None = None,
        source_id: int | None = None,
        source_uid: str | None = None,
    ) -> str:
        """Verify the originating run and source while holding the owner write lock."""
        row = self.backend.execute(
            """SELECT r.monitor_uid FROM reader_active_runs r
               WHERE r.user_id = ? AND r.id = ? AND r.job_id = COALESCE(?, r.job_id)
                 AND (CAST(? AS BIGINT) IS NULL OR EXISTS (
                     SELECT 1 FROM sources s WHERE s.id = ? AND s.user_id = r.user_id
                       AND s.uid = COALESCE(?, s.uid) AND s.created_at <= r.started_at
                       AND NOT EXISTS (SELECT 1 FROM reader_invalidations x
                           WHERE x.user_id = r.user_id AND x.source_id = s.id
                             AND x.invalidated_seq >= r.started_seq)))""",
            (self.user_id, run_id, job_id, source_id, source_id, source_uid),
            connection=conn,
        ).first
        if not row:
            raise KeyError("run_not_found")
        return str(row["monitor_uid"])

    def append_run_item(
        self, run_id: int, media_id: int, source_id: int | None = None, *, source_uid: str | None = None
    ) -> None:
        """Append only for a still-authorized worker."""
        with self.transaction() as conn:
            next_reader_sequence(self, conn, require_ready=False)
            self._require_live_run(conn, run_id, source_id=source_id, source_uid=source_uid)
            self.backend.execute(
                """INSERT INTO scrape_run_items (run_id, media_id, source_id)
                   VALUES (?, ?, ?) ON CONFLICT(run_id, media_id) DO NOTHING""",
                (run_id, media_id, source_id),
                connection=conn,
            )

    def list_run_media_ids(self, run_id: int, limit: int = 1000) -> list[int]:
        # Ensure run ownership before returning media links.
        self.get_run(run_id)
        rows = self.backend.execute(
            "SELECT media_id FROM scrape_run_items WHERE run_id = ? ORDER BY media_id LIMIT ?",
            (run_id, limit),
        ).rows
        mids: list[int] = []
        for r in rows:
            v = r.get("media_id")
            try:
                mids.append(int(v))
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                continue
        return mids

    # ------------------------
    # Scraped items
    # ------------------------
    @staticmethod
    def _item_rank(alias: str) -> str:
        """SQL rank of a recorded item: full text, then a failed or filtered copy, then a repeat."""
        return f"CASE {alias}.status WHEN 'ingested' THEN 2 WHEN 'duplicate' THEN 0 ELSE 1 END"

    def _repeated_item_clause(self) -> str:
        """SQL for an item ``si`` that repeats an article its Watchlist already lists.

        Runs log an article every time they meet it, so lists and counts outside a run skip
        all but the best and latest row. The address prefix only serves the index: whole
        addresses can exceed what Postgres accepts in one.
        """
        newer, own = self._item_rank("other"), self._item_rank("si")
        return f"""EXISTS (
            SELECT 1 FROM scraped_items other JOIN scrape_jobs oj ON oj.id = other.job_id
            WHERE other.source_id = si.source_id
              AND SUBSTR(other.url, 1, 500) = SUBSTR(si.url, 1, 500) AND other.url = si.url
              AND other.id <> si.id AND oj.user_id = sj.user_id
              AND COALESCE(oj.watchlist_id, 0) = COALESCE(sj.watchlist_id, 0)
              AND ({newer} > {own} OR ({newer} = {own} AND other.id > si.id))
        )"""  # nosec B608

    def _was_read(self, *, job_id: int, source_id: int, url: str | None) -> bool:
        """Whether the Watchlist's current row for this article is read."""
        if not url:
            return False
        rank = self._item_rank("si")
        return bool(
            self.backend.execute(
                f"""
                SELECT si.reviewed
                FROM scraped_items si JOIN scrape_jobs sj ON sj.id = si.job_id
                JOIN scrape_jobs own ON own.id = ?
                WHERE si.source_id = ? AND SUBSTR(si.url, 1, 500) = SUBSTR(?, 1, 500) AND si.url = ?
                  AND sj.user_id = own.user_id AND COALESCE(sj.watchlist_id, 0) = COALESCE(own.watchlist_id, 0)
                ORDER BY {rank} DESC, si.id DESC
                LIMIT 1
                """,  # nosec B608
                (job_id, source_id, url, url),
            ).scalar
        )

    def record_scraped_item(
        self,
        *,
        run_id: int | None,
        job_id: int | None,
        source_id: int,
        media_id: int | None,
        media_uuid: str | None,
        url: str | None,
        title: str | None,
        summary: str | None,
        published_at: str | None,
        tags: list[str] | None,
        status: str,
        content: str | None = None,
        source_uid: str | None = None,
    ) -> ScrapedItemRow:
        """Persist the original result independently of later triage changes."""
        published_at = normalize_published_at(published_at)
        if (run_id is None) != (job_id is None):
            raise ValueError("incomplete_run_provenance")
        with self.transaction() as conn:
            seq = next_reader_sequence(self, conn, require_ready=job_id is None)
            source = self.backend.execute(
                "SELECT uid FROM sources WHERE id = ? AND user_id = ? AND uid = COALESCE(?, uid)",
                (source_id, self.user_id, source_uid),
                connection=conn,
            ).first
            if not source:
                raise KeyError("source_not_found")
            monitor_uid = None
            if run_id is not None:
                monitor_uid = self._require_live_run(
                    conn, run_id, job_id=job_id, source_id=source_id, source_uid=source["uid"]
                )
            uid = str(uuid4())
            result = self.backend.execute(
                """
                INSERT INTO scraped_items (
                    run_id, job_id, source_id, media_id, media_uuid, url, title,
                    summary, content, published_at, tags_json, status, created_at,
                    user_id, uid, source_uid, monitor_uid, arrival_seq, ingestion_outcome,
                    delivery_key, read_origin, reader_dirty
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'initial', 0)
                RETURNING id
                """,
                (
                    run_id,
                    job_id,
                    source_id,
                    media_id,
                    media_uuid,
                    url,
                    title,
                    summary,
                    content,
                    published_at,
                    json.dumps(tags or []),
                    status,
                    _utcnow_iso(),
                    self.user_id,
                    uid,
                    source["uid"],
                    monitor_uid,
                    seq,
                    status,
                    "legacy:" + uid,
                ),
                connection=conn,
            )
            new_id = int(result.scalar)
        return self.get_item(new_id)

    def get_item(self, item_id: int) -> ScrapedItemRow:
        row = self.backend.execute(
            f"""
            SELECT {_READER_ITEM_COLUMNS}
            FROM reader_items si
            WHERE si.id = ? AND si.owner_id = ?
            """,  # nosec B608
            (item_id, self.user_id),
        ).first
        if not row:
            raise KeyError("item_not_found")
        return ScrapedItemRow(**row)

    def reader_targets(self, uids: tuple[UUID, ...], connection: Any, frozen_seq: int) -> list[ScrapedItemRow]:
        """Reauthorize exact copies without loading article bodies or expanding shared URLs."""
        placeholders = ",".join("?" for _ in uids)
        rows = self.backend.execute(
            f"""
            SELECT si.id, si.run_id, si.job_id, si.source_id, si.media_id, si.media_uuid,
                   NULL AS url, NULL AS title, NULL AS summary, NULL AS content, NULL AS published_at,
                   NULL AS tags_json, si.status, si.reviewed, si.queued_for_briefing, si.created_at,
                   si.uid, si.user_id, si.source_uid, si.monitor_uid, si.ingestion_outcome,
                   si.arrival_seq, si.is_read, si.read_version, si.read_origin, si.review_writer
            FROM reader_items si
            WHERE si.owner_id = ? AND si.uid IN ({placeholders}) AND {_READER_ELIGIBLE}
              AND NOT EXISTS (SELECT 1 FROM reader_invalidations x
                              WHERE x.user_id = si.owner_id AND x.invalidated_seq > ?
                              AND x.target_uid IN (si.uid, si.source_uid, si.monitor_uid))
            """,  # nosec B608
            (self.user_id, *(str(uid) for uid in uids), frozen_seq),
            connection=connection,
        ).rows
        by_uid = {UUID(row["uid"]): ScrapedItemRow(**row) for row in rows}
        return [by_uid[uid] for uid in uids if uid in by_uid]

    @staticmethod
    def _validate_item_sort(sort: str | None) -> str:
        value = str(sort or "created_desc").strip()
        aliases = {
            "newest": "created_desc",
            "oldest": "created_asc",
            "unreadFirst": "unread_first",
            "unread_first": "unread_first",
        }
        normalized = aliases.get(value, value.lower())
        if normalized not in {
            "created_desc",
            "created_asc",
            "published_desc",
            "published_asc",
            "unread_first",
            "source_asc",
            "alert_severity_desc",
        }:
            raise ValueError("invalid_item_sort")
        return normalized

    @staticmethod
    def _item_order_sql(sort: str) -> str:
        if sort == "created_asc":
            return "si.created_at ASC, si.id ASC"
        if sort == "published_desc":
            return f"{_ITEM_PUBLISHED_SQL} DESC, si.id DESC"
        if sort == "published_asc":
            return f"{_ITEM_PUBLISHED_SQL} ASC, si.id ASC"
        if sort == "unread_first":
            return (
                f"CASE WHEN {_READER_ELIGIBLE} AND si.is_read = FALSE THEN 0 ELSE 1 END, "
                f"{_ITEM_PUBLISHED_SQL} DESC, si.id DESC"
            )
        if sort == "source_asc":
            return "si.source_id ASC, si.created_at DESC, si.id DESC"
        if sort == "alert_severity_desc":
            return """
                COALESCE((
                    SELECT MAX(
                        CASE wca.severity
                            WHEN 'critical' THEN 5
                            WHEN 'high' THEN 4
                            WHEN 'medium' THEN 3
                            WHEN 'low' THEN 2
                            WHEN 'info' THEN 1
                            ELSE 0
                        END
                    )
                    FROM watchlist_content_alerts wca
                    WHERE wca.user_id = si.owner_id
                      AND wca.watchlist_id = si.owner_watchlist_id
                      AND wca.item_id = si.id
                ), 0) DESC,
                si.created_at DESC,
                si.id DESC
            """
        return "si.created_at DESC, si.id DESC"

    def _build_item_alert_exists_clause(
        self,
        *,
        alert_status: str | None = None,
        alert_severity: str | None = None,
        alert_rule_id: int | None = None,
    ) -> tuple[str, list[Any]]:
        where = [
            "wca.user_id = si.owner_id",
            "wca.watchlist_id = si.owner_watchlist_id",
            "wca.item_id = si.id",
        ]
        params: list[Any] = []
        if alert_status is not None:
            where.append("wca.status = ?")
            params.append(self._validate_content_alert_status(alert_status))
        if alert_severity is not None:
            where.append("wca.severity = ?")
            params.append(self._validate_content_alert_severity(alert_severity))
        if alert_rule_id is not None:
            where.append("wca.rule_id = ?")
            params.append(int(alert_rule_id))
        clause = f"EXISTS (SELECT 1 FROM watchlist_content_alerts wca WHERE {' AND '.join(where)})"  # nosec B608
        return clause, params

    def get_item_alert_summaries(
        self,
        item_ids: list[int],
        *,
        watchlist_id: int | None = None,
    ) -> dict[int, dict[str, Any]]:
        if not item_ids:
            return {}
        placeholders = ",".join("?" for _ in item_ids)
        where = ["user_id = ?", f"item_id IN ({placeholders})"]
        params: list[Any] = [self.user_id, *[int(item_id) for item_id in item_ids]]
        if watchlist_id is not None:
            where.append("watchlist_id = ?")
            params.append(int(watchlist_id))
        rows = self.backend.execute(
            f"""
            SELECT id, item_id, rule_id, severity, status, created_at, matched_text
            FROM watchlist_content_alerts
            WHERE {' AND '.join(where)}
            ORDER BY item_id ASC, created_at ASC, id ASC
            """,  # nosec B608
            tuple(params),
        ).rows
        summaries: dict[int, dict[str, Any]] = {}
        severity_rank = {"info": 1, "low": 2, "medium": 3, "high": 4, "critical": 5}
        for row in rows:
            item_id = int(row["item_id"])
            summary = summaries.setdefault(
                item_id,
                {
                    "total": 0,
                    "unread": 0,
                    "read": 0,
                    "dismissed": 0,
                    "highest_severity": None,
                    "latest_alert_id": None,
                    "latest_alert_status": None,
                    "latest_alert_created_at": None,
                    "latest_matched_text": None,
                    "rule_ids": [],
                    "severities": [],
                },
            )
            status = str(row.get("status") or "")
            severity = str(row.get("severity") or "")
            summary["total"] += 1
            if status in {"unread", "read", "dismissed"}:
                summary[status] += 1
            rule_id = int(row["rule_id"])
            if rule_id not in summary["rule_ids"]:
                summary["rule_ids"].append(rule_id)
            if severity and severity not in summary["severities"]:
                summary["severities"].append(severity)
            highest = summary["highest_severity"]
            if highest is None or severity_rank.get(severity, 0) > severity_rank.get(str(highest), 0):
                summary["highest_severity"] = severity

            created_at = str(row.get("created_at") or "")
            latest_created_at = str(summary["latest_alert_created_at"] or "")
            latest_id = int(summary["latest_alert_id"] or 0)
            row_id = int(row["id"])
            if (created_at, row_id) >= (latest_created_at, latest_id):
                summary["latest_alert_id"] = row_id
                summary["latest_alert_status"] = status
                summary["latest_alert_created_at"] = created_at
                summary["latest_matched_text"] = row.get("matched_text")
        return summaries

    def _source_belongs_to_watchlist(self, *, watchlist_id: int, source_id: int) -> bool:
        row = self.backend.execute(
            """
            SELECT 1
            FROM reader_watchlist_sources ws
            JOIN sources s ON s.id = ws.source_id
            WHERE ws.watchlist_id = ? AND ws.source_id = ? AND s.user_id = ?
            """,
            (int(watchlist_id), int(source_id), self.user_id),
        ).first
        return bool(row)

    @staticmethod
    def _normalize_item_saved_view_name(name: str) -> str:
        value = str(name or "").strip()
        if not value:
            raise ValueError("saved_view_name_required")
        if len(value) > 120:
            raise ValueError("saved_view_name_too_long")
        return value

    def _normalize_item_filter_payload(
        self,
        filters: dict[str, Any] | None,
        *,
        watchlist_id: int,
        allow_smart_filter: bool = False,
    ) -> dict[str, Any]:
        payload = dict(filters or {})
        normalized: dict[str, Any] = {}
        for key, value in payload.items():
            if key not in _VALID_ITEM_SAVED_VIEW_FILTER_KEYS:
                raise ValueError("invalid_saved_view_filter")
            if value is None or value == "":
                continue
            if key == "source_id":
                source_id = int(value)
                if not self._source_belongs_to_watchlist(watchlist_id=watchlist_id, source_id=source_id):
                    raise ValueError("source_not_in_watchlist")
                normalized[key] = source_id
            elif key in {"run_id", "job_id", "group_id", "alert_rule_id"}:
                normalized[key] = int(value)
            elif key in {"reviewed", "is_read", "queued_for_briefing", "has_alert"}:
                boolean = str(value).strip().casefold()
                if boolean not in {"true", "false", "1", "0"}:
                    raise ValueError("invalid_saved_view_filter")
                normalized[key] = boolean in {"true", "1"}
            elif key == "alert_status":
                normalized[key] = self._validate_content_alert_status(str(value))
            elif key == "alert_severity":
                normalized[key] = self._validate_content_alert_severity(str(value))
            elif key == "smart_filter":
                if not allow_smart_filter:
                    raise ValueError("invalid_saved_view_filter")
                smart_filter = str(value).strip()
                if smart_filter not in _VALID_ITEM_SAVED_VIEW_SMART_FILTERS:
                    raise ValueError("invalid_saved_view_filter")
                normalized[key] = smart_filter
            else:
                normalized[key] = str(value)
        return normalized

    def _demote_preference_default(
        self, conn: Any, *, updated_at: str, watchlist_id: int | None = None, except_id: int | None = None
    ) -> None:
        """Serialize a replacement even when its owner or watchlist has no default yet."""
        params: list[Any] = [0, updated_at, self.user_id]
        if watchlist_id is None:
            lock_key = f"watchlists:output-preset:{self.user_id}"
            query = "UPDATE watchlist_output_presets SET is_default = ?, updated_at = ? WHERE user_id = ?"
        else:
            lock_key = f"watchlists:saved-view:{self.user_id}:{watchlist_id}"
            query = (
                "UPDATE watchlist_item_saved_views SET is_default = ?, updated_at = ? "
                "WHERE user_id = ? AND watchlist_id = ?"
            )
            params.append(watchlist_id)
        # SQLite's write transaction already holds BEGIN IMMEDIATE. A PostgreSQL
        # row lock alone cannot serialize two setters when the scope is empty.
        if self.backend.backend_type == BackendType.POSTGRESQL:
            self.backend.execute("SELECT pg_advisory_xact_lock(hashtextextended(?, 0))", (lock_key,), connection=conn)
        query += " AND is_default <> 0"
        if except_id is not None:
            query += " AND id <> ?"
            params.append(except_id)
        self.backend.execute(query, tuple(params), connection=conn)

    def create_item_saved_view(
        self,
        *,
        watchlist_id: int,
        name: str,
        filters: dict[str, Any] | None,
        sort: str | None = None,
        is_default: bool = False,
    ) -> WatchlistItemSavedViewRow:
        self.get_watchlist(int(watchlist_id))
        clean_name = self._normalize_item_saved_view_name(name)
        clean_sort = self._validate_item_sort(sort)
        clean_filters = self._normalize_item_filter_payload(
            filters,
            watchlist_id=int(watchlist_id),
            allow_smart_filter=True,
        )
        now = _utcnow_iso()
        with self.transaction() as conn:
            if is_default:
                self._demote_preference_default(conn, watchlist_id=int(watchlist_id), updated_at=now)
            res = self._execute_insert(
                """
                INSERT INTO watchlist_item_saved_views
                    (user_id, watchlist_id, name, filters_json, sort, is_default, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.user_id,
                    int(watchlist_id),
                    clean_name,
                    json.dumps(clean_filters, sort_keys=True),
                    clean_sort,
                    1 if is_default else 0,
                    now,
                    now,
                ),
                connection=conn,
            )
            view_id = self._extract_lastrowid(res)
            if not view_id:
                raise RuntimeError("failed_to_create_item_saved_view")
            return self.get_item_saved_view(view_id=view_id, watchlist_id=int(watchlist_id), connection=conn)

    def get_item_saved_view(
        self, *, view_id: int, watchlist_id: int, connection: Any | None = None
    ) -> WatchlistItemSavedViewRow:
        row = self.backend.execute(
            """
            SELECT id, user_id, watchlist_id, name, filters_json, sort, is_default, created_at, updated_at
            FROM watchlist_item_saved_views
            WHERE id = ? AND user_id = ? AND watchlist_id = ?
            """,
            (int(view_id), self.user_id, int(watchlist_id)),
            connection=connection,
        ).first
        if not row:
            raise KeyError("item_saved_view_not_found")
        return WatchlistItemSavedViewRow(**row)

    def list_item_saved_views(self, *, watchlist_id: int) -> list[WatchlistItemSavedViewRow]:
        self.get_watchlist(int(watchlist_id))
        rows = self.backend.execute(
            """
            SELECT id, user_id, watchlist_id, name, filters_json, sort, is_default, created_at, updated_at
            FROM watchlist_item_saved_views
            WHERE user_id = ? AND watchlist_id = ?
            ORDER BY is_default DESC, updated_at DESC, id DESC
            """,
            (self.user_id, int(watchlist_id)),
        ).rows
        return [WatchlistItemSavedViewRow(**row) for row in rows]

    def update_item_saved_view(
        self,
        *,
        view_id: int,
        watchlist_id: int,
        fields: dict[str, Any],
    ) -> WatchlistItemSavedViewRow:
        current = self.get_item_saved_view(view_id=int(view_id), watchlist_id=int(watchlist_id))
        if not fields:
            return current
        sets: list[str] = []
        params: list[Any] = []
        if "name" in fields and fields["name"] is not None:
            sets.append("name = ?")
            params.append(self._normalize_item_saved_view_name(str(fields["name"])))
        if "filters" in fields and fields["filters"] is not None:
            clean_filters = self._normalize_item_filter_payload(
                dict(fields["filters"] or {}),
                watchlist_id=int(watchlist_id),
                allow_smart_filter=True,
            )
            sets.append("filters_json = ?")
            params.append(json.dumps(clean_filters, sort_keys=True))
        if "sort" in fields and fields["sort"] is not None:
            sets.append("sort = ?")
            params.append(self._validate_item_sort(str(fields["sort"])))
        make_default = bool(fields.get("is_default"))
        if fields.get("is_default") is not None:
            sets.append("is_default = ?")
            params.append(int(make_default))
        if not sets:
            return current
        now = _utcnow_iso()
        sets.append("updated_at = ?")
        params.append(now)
        params.extend([int(view_id), self.user_id, int(watchlist_id)])
        with self.transaction() as conn:
            if make_default:
                self._demote_preference_default(
                    conn, watchlist_id=int(watchlist_id), except_id=int(view_id), updated_at=now
                )
            self.backend.execute(
                f"""
                UPDATE watchlist_item_saved_views
                SET {', '.join(sets)}
                WHERE id = ? AND user_id = ? AND watchlist_id = ?
                """,  # nosec B608
                tuple(params),
                connection=conn,
            )
            return self.get_item_saved_view(view_id=int(view_id), watchlist_id=int(watchlist_id), connection=conn)

    def delete_item_saved_view(self, *, view_id: int, watchlist_id: int) -> bool:
        result = self.backend.execute(
            "DELETE FROM watchlist_item_saved_views WHERE id = ? AND user_id = ? AND watchlist_id = ?",
            (int(view_id), self.user_id, int(watchlist_id)),
        )
        return int(getattr(result, "rowcount", 0) or 0) > 0

    @staticmethod
    def _normalize_output_preset_name(name: str) -> str:
        value = str(name or "").strip()
        if not value:
            raise ValueError("output_preset_name_required")
        if len(value) > 120:
            raise ValueError("output_preset_name_too_long")
        return value

    @staticmethod
    def _normalize_output_preset_description(description: str | None) -> str | None:
        if description is None:
            return None
        value = str(description).strip()
        if not value:
            return None
        if len(value) > 500:
            raise ValueError("output_preset_description_too_long")
        return value

    @staticmethod
    def _normalize_output_prefs_payload(output_prefs: Any) -> dict[str, Any]:
        if output_prefs is None:
            return {}
        if not isinstance(output_prefs, dict):
            raise ValueError("output_preset_prefs_invalid")
        try:
            serialized = json.dumps(output_prefs, sort_keys=True)
            parsed = json.loads(serialized)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError("output_preset_prefs_invalid") from exc
        if not isinstance(parsed, dict):
            raise ValueError("output_preset_prefs_invalid")
        return parsed

    def _check_output_preset_name_available(self, *, name: str, exclude_id: int | None = None) -> None:
        if self._output_preset_name_taken(name=name, exclude_id=exclude_id):
            raise ValueError("output_preset_name_exists")

    def _output_preset_name_taken(self, *, name: str, exclude_id: int | None = None) -> bool:
        row = self.backend.execute(
            """
            SELECT id
            FROM watchlist_output_presets
            WHERE user_id = ? AND LOWER(name) = LOWER(?)
            """,
            (self.user_id, name),
        ).first
        if not row:
            return False
        existing_id = row.get("id")
        if existing_id is None:
            return False
        return exclude_id is None or int(existing_id) != int(exclude_id)

    def _raise_output_preset_constraint_error(
        self, exc: _DatabaseError, *, name: str | None, exclude_id: int | None = None
    ) -> NoReturn:
        if isinstance(exc, UniqueConstraintError) and name is not None:
            try:
                self._check_output_preset_name_available(name=name, exclude_id=exclude_id)
            except ValueError as conflict:
                raise conflict from exc
        raise exc

    def create_output_preset(
        self,
        *,
        name: str,
        description: str | None = None,
        output_prefs: dict[str, Any] | None = None,
        is_default: bool = False,
    ) -> WatchlistOutputPresetRow:
        clean_name = self._normalize_output_preset_name(name)
        clean_description = self._normalize_output_preset_description(description)
        clean_output_prefs = self._normalize_output_prefs_payload(output_prefs)
        self._check_output_preset_name_available(name=clean_name)
        now = _utcnow_iso()
        try:
            with self.transaction() as conn:
                if is_default:
                    self._demote_preference_default(conn, updated_at=now)
                res = self._execute_insert(
                    """
                    INSERT INTO watchlist_output_presets
                        (user_id, name, description, output_prefs_json, is_default, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.user_id,
                        clean_name,
                        clean_description,
                        json.dumps(clean_output_prefs, sort_keys=True),
                        1 if is_default else 0,
                        now,
                        now,
                    ),
                    connection=conn,
                )
                preset_id = self._extract_lastrowid(res)
                if not preset_id:
                    raise RuntimeError("failed_to_create_output_preset")
                return self.get_output_preset(preset_id=preset_id, connection=conn)
        except _DatabaseError as exc:
            self._raise_output_preset_constraint_error(exc, name=clean_name)

    def get_output_preset(self, *, preset_id: int, connection: Any | None = None) -> WatchlistOutputPresetRow:
        row = self.backend.execute(
            """
            SELECT id, user_id, name, description, output_prefs_json, is_default, created_at, updated_at
            FROM watchlist_output_presets
            WHERE id = ? AND user_id = ?
            """,
            (int(preset_id), self.user_id),
            connection=connection,
        ).first
        if not row:
            raise KeyError("output_preset_not_found")
        return WatchlistOutputPresetRow(**row)

    def list_output_presets(self) -> list[WatchlistOutputPresetRow]:
        rows = self.backend.execute(
            """
            SELECT id, user_id, name, description, output_prefs_json, is_default, created_at, updated_at
            FROM watchlist_output_presets
            WHERE user_id = ?
            ORDER BY is_default DESC, updated_at DESC, id DESC
            """,
            (self.user_id,),
        ).rows
        return [WatchlistOutputPresetRow(**row) for row in rows]

    def update_output_preset(
        self,
        *,
        preset_id: int,
        fields: dict[str, Any],
    ) -> WatchlistOutputPresetRow:
        current = self.get_output_preset(preset_id=int(preset_id))
        if not fields:
            return current
        sets: list[str] = []
        params: list[Any] = []
        clean_name: str | None = None
        make_default = False
        if "name" in fields and fields["name"] is not None:
            clean_name = self._normalize_output_preset_name(str(fields["name"]))
            self._check_output_preset_name_available(name=clean_name, exclude_id=int(preset_id))
            sets.append("name = ?")
            params.append(clean_name)
        if "description" in fields:
            sets.append("description = ?")
            params.append(self._normalize_output_preset_description(fields["description"]))
        if "output_prefs" in fields and fields["output_prefs"] is not None:
            clean_output_prefs = self._normalize_output_prefs_payload(fields["output_prefs"])
            sets.append("output_prefs_json = ?")
            params.append(json.dumps(clean_output_prefs, sort_keys=True))
        if "is_default" in fields and fields["is_default"] is not None:
            make_default = bool(fields["is_default"])
            sets.append("is_default = ?")
            params.append(1 if make_default else 0)
        if not sets:
            return current
        now = _utcnow_iso()
        sets.append("updated_at = ?")
        params.append(now)
        params.extend([int(preset_id), self.user_id])
        try:
            with self.transaction() as conn:
                if make_default:
                    self._demote_preference_default(conn, except_id=int(preset_id), updated_at=now)
                self.backend.execute(
                    f"""
                    UPDATE watchlist_output_presets
                    SET {', '.join(sets)}
                    WHERE id = ? AND user_id = ?
                    """,  # nosec B608
                    tuple(params),
                    connection=conn,
                )
                return self.get_output_preset(preset_id=int(preset_id), connection=conn)
        except _DatabaseError as exc:
            self._raise_output_preset_constraint_error(exc, name=clean_name, exclude_id=int(preset_id))

    def delete_output_preset(self, *, preset_id: int) -> bool:
        result = self.backend.execute(
            "DELETE FROM watchlist_output_presets WHERE id = ? AND user_id = ?",
            (int(preset_id), self.user_id),
        )
        return int(getattr(result, "rowcount", 0) or 0) > 0

    @staticmethod
    def _clone_output_prefs_value(value: Any) -> Any:
        try:
            return json.loads(json.dumps(value, sort_keys=True))
        except (TypeError, ValueError, json.JSONDecodeError):
            return value

    @classmethod
    def _apply_known_nested_output_prefs(
        cls,
        *,
        base_value: Any,
        preset_value: Any,
        preset_has_key: bool,
        known_keys: set[str],
    ) -> Any | None:
        if not preset_has_key:
            if not isinstance(base_value, dict):
                return None
            preserved = {
                key: cls._clone_output_prefs_value(value)
                for key, value in base_value.items()
                if key not in known_keys
            }
            return preserved or None
        if preset_value is None:
            return None
        if not isinstance(preset_value, dict):
            return cls._clone_output_prefs_value(preset_value)
        preserved = (
            {
                key: cls._clone_output_prefs_value(value)
                for key, value in base_value.items()
                if key not in known_keys
            }
            if isinstance(base_value, dict)
            else {}
        )
        for key, value in preset_value.items():
            preserved[key] = cls._clone_output_prefs_value(value)
        return preserved or None

    @classmethod
    def apply_output_prefs_preset(
        cls,
        *,
        base_output_prefs: dict[str, Any] | None,
        preset_output_prefs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        base = cls._normalize_output_prefs_payload(base_output_prefs)
        preset = cls._normalize_output_prefs_payload(preset_output_prefs)
        result = cls._clone_output_prefs_value(base)
        if not isinstance(result, dict):
            result = {}

        nested_specs = {
            "template": _OUTPUT_PRESET_TEMPLATE_KEYS,
            "retention": _OUTPUT_PRESET_RETENTION_KEYS,
            "deliveries": _OUTPUT_PRESET_DELIVERY_CHANNEL_KEYS,
            "auto_output": _OUTPUT_PRESET_AUTO_OUTPUT_KEYS,
        }
        for key, known_keys in nested_specs.items():
            merged_value = cls._apply_known_nested_output_prefs(
                base_value=base.get(key),
                preset_value=preset.get(key),
                preset_has_key=key in preset,
                known_keys=known_keys,
            )
            if merged_value is None:
                result.pop(key, None)
            else:
                result[key] = merged_value

        for key in _OUTPUT_PRESET_TOP_LEVEL_KEYS:
            result.pop(key, None)
            if key in preset and preset[key] is not None:
                result[key] = cls._clone_output_prefs_value(preset[key])

        handled_keys = set(nested_specs) | _OUTPUT_PRESET_TOP_LEVEL_KEYS
        for key, value in preset.items():
            if key not in handled_keys:
                result[key] = cls._clone_output_prefs_value(value)

        return result

    def apply_output_preset(
        self,
        *,
        preset_id: int,
        base_output_prefs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        preset = self.get_output_preset(preset_id=int(preset_id))
        try:
            preset_output_prefs = json.loads(preset.output_prefs_json or "{}")
        except json.JSONDecodeError:
            preset_output_prefs = {}
        return self.apply_output_prefs_preset(
            base_output_prefs=base_output_prefs,
            preset_output_prefs=preset_output_prefs if isinstance(preset_output_prefs, dict) else {},
        )

    def report_exclusions(
        self, *, run_id: int, included_ids: list[int], explicit: bool, limit: int
    ) -> tuple[list[dict[str, Any]], int]:
        """Count exclusions and preview them from one snapshot, even for a zero-size preview."""
        backend = self.backend
        # Bind the whole selection once, including runs larger than SQLite's variable limit.
        selected = (
            "SELECT CAST(value AS BIGINT) FROM jsonb_array_elements_text(CAST(? AS JSONB))"
            if backend.backend_type == BackendType.POSTGRESQL
            else "SELECT value FROM json_each(?)"
        )
        # The default report never treats older ingested rows beyond its own cap as exclusions.
        status_filter = "" if explicit else "AND si.status <> 'ingested'"
        rows = backend.execute(
            f"""
            WITH excluded AS (
                SELECT si.id, si.created_at
                FROM scraped_items si JOIN scrape_jobs sj ON sj.id = si.job_id
                WHERE sj.user_id = ? AND si.run_id = ?
                  AND si.id NOT IN ({selected}) {status_filter}
            ), preview AS (
                SELECT id, created_at FROM excluded ORDER BY created_at DESC, id DESC LIMIT ?
            )
            SELECT totals.total, si.id, si.title, si.url, si.status, si.queued_for_briefing
            FROM (SELECT COUNT(*) AS total FROM excluded) totals
            LEFT JOIN preview p ON TRUE
            LEFT JOIN scraped_items si ON si.id = p.id
            ORDER BY p.created_at DESC, p.id DESC
            """,  # nosec B608 - fixed backend and selection clauses
            (self.user_id, run_id, json.dumps(included_ids), max(0, limit)),
        ).rows
        total = int(rows[0]["total"])
        return [
            {key: value for key, value in row.items() if key != "total"} for row in rows if row["id"] is not None
        ], total

    @staticmethod
    def _reader_item_view(run_id: int | None, job_id: int | None) -> str:
        """Project the accepting run without multiplying source or Watchlist rows."""
        if run_id is None and job_id is None:
            return "reader_items"
        return """(
            SELECT i.id, COALESCE(p.run_id, i.run_id) AS run_id, COALESCE(p.job_id, i.job_id) AS job_id,
                   i.source_id,i.media_id,i.media_uuid,i.url,i.title,i.summary,i.content,i.published_at,
                   i.tags_json,i.status,i.reviewed,i.queued_for_briefing,i.created_at,i.uid,i.user_id,i.source_uid,
                   COALESCE(p.monitor_uid,i.monitor_uid) AS monitor_uid,i.ingestion_outcome,i.captured_outcome,i.delivery_key,
                   i.arrival_seq,i.is_read,i.read_version,i.read_origin,i.review_writer,i.owner_id,
                   COALESCE(p.watchlist_id,i.owner_watchlist_id) AS owner_watchlist_id
            FROM reader_items i LEFT JOIN reader_delivery_provenance p
                 ON p.user_id=i.owner_id AND p.entry_uid=i.uid
        )"""

    @staticmethod
    def _watchlist_item_scope() -> str:
        """Authorize accepted feed occurrences through current source memberships."""
        return """((si.owner_watchlist_id = ? AND (si.delivery_key IS NULL OR substr(si.delivery_key,1,7)='legacy:'
               OR si.ingestion_outcome<>'ingested')) OR (si.ingestion_outcome='ingested'
               AND substr(si.delivery_key,1,7)<>'legacy:' AND EXISTS (
                   SELECT 1 FROM reader_watchlist_sources s JOIN watchlists w ON w.uid=s.watchlist_uid
                   AND w.deleted_at IS NULL
                   WHERE w.user_id=si.owner_id AND s.source_uid=si.source_uid AND s.watchlist_id=?)))"""

    def _item_filters(
        self,
        *,
        run_id: int | None,
        job_id: int | None,
        source_id: int | None,
        watchlist_id: int | None,
        status: str | None,
        reviewed: bool | None,
        is_read: bool | None,
        queued_for_briefing: bool | None,
        search: str | None,
        since: str | None,
        until: str | None,
        has_alert: bool | None,
        alert_status: str | None,
        alert_severity: str | None,
        alert_rule_id: int | None,
        group_id: int | None = None,
        include_noise: bool | None = None,
        reader_only: bool = False,
    ) -> tuple[list[str], list[Any]]:
        """Use one scope for paging, counts, search and query-based triage."""
        where = ["si.owner_id = ?"]
        params: list[Any] = [self.user_id]
        if run_id is not None:
            where.append("si.run_id = ?")
            params.append(run_id)
        if job_id is not None:
            where.append("si.job_id = ?")
            params.append(job_id)
        if source_id is not None:
            where.append("si.source_id = ?")
            params.append(source_id)
        if group_id is not None:
            where.append(
                "EXISTS (SELECT 1 FROM reader_source_groups sg JOIN groups g ON g.id = sg.group_id "
                "WHERE sg.source_id = si.source_id AND sg.group_id = ? AND g.user_id = ?)"
            )
            params.extend([int(group_id), self.user_id])
        if watchlist_id is not None:
            where.append(self._watchlist_item_scope())
            params.extend([int(watchlist_id), int(watchlist_id)])
        if status:
            where.append("si.status = ?")
            params.append(status)
        elif include_noise is False:
            where.append("si.status NOT IN ('filtered', 'duplicate')")
        # Preserve explicit historical run/job and diagnostic views. Unread filters
        # always address eligible source articles, even within a run.
        if (
            reader_only
            or is_read is not None
            or (run_id is None and job_id is None and status not in {"error", "filtered", "duplicate", "ignored"})
        ):
            where.append(_READER_ELIGIBLE)
        if is_read is not None:
            where.append("si.is_read = ?")
            params.append(is_read)
        if reviewed is not None:
            where.append("si.reviewed = ?")
            params.append(1 if reviewed else 0)
        if queued_for_briefing is not None:
            where.append("si.queued_for_briefing = ?")
            params.append(1 if queued_for_briefing else 0)
        if since:
            where.append("si.created_at >= ?")
            start = self._parse_iso_utc(since)
            params.append(start.isoformat() if start else since)
        if until:
            where.append("si.created_at <= ?")
            params.append(until)
        if search:
            like = f"%{_escape_like_literal(str(search))}%"
            where.append(
                "("
                "si.title LIKE ? ESCAPE '\\' OR "
                "si.summary LIKE ? ESCAPE '\\' OR "
                "si.content LIKE ? ESCAPE '\\'"
                ")"
            )
            params.extend([like, like, like])
        alert_filters_requested = alert_status is not None or alert_severity is not None or alert_rule_id is not None
        if has_alert is False and alert_filters_requested:
            raise ValueError("alert_filters_conflict_with_has_alert_false")
        if has_alert is not None or alert_filters_requested:
            alert_clause, alert_params = self._build_item_alert_exists_clause(
                alert_status=alert_status,
                alert_severity=alert_severity,
                alert_rule_id=alert_rule_id,
            )
            where.append(alert_clause if has_alert is not False else f"NOT {alert_clause}")
            params.extend(alert_params)
        return where, params

    def list_items(
        self,
        *,
        run_id: int | None = None,
        job_id: int | None = None,
        source_id: int | None = None,
        status: str | None = None,
        reviewed: bool | None = None,
        is_read: bool | None = None,
        queued_for_briefing: bool | None = None,
        search: str | None = None,
        since: str | None = None,
        until: str | None = None,
        watchlist_id: int | None = None,
        sort: str | None = None,
        has_alert: bool | None = None,
        alert_status: str | None = None,
        alert_severity: str | None = None,
        alert_rule_id: int | None = None,
        include_alert_summary: bool = False,
        group_id: int | None = None,
        include_noise: bool | None = None,
        reader_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[ScrapedItemRow], int]:
        sort_mode = self._validate_item_sort(sort)
        item_view = self._reader_item_view(run_id, job_id)
        where, params = self._item_filters(
            run_id=run_id,
            job_id=job_id,
            source_id=source_id,
            group_id=group_id,
            include_noise=include_noise,
            watchlist_id=watchlist_id,
            status=status,
            reviewed=reviewed,
            is_read=is_read,
            queued_for_briefing=queued_for_briefing,
            reader_only=reader_only,
            search=search,
            since=since,
            until=until,
            has_alert=has_alert,
            alert_status=alert_status,
            alert_severity=alert_severity,
            alert_rule_id=alert_rule_id,
        )
        where_sql = " AND ".join(where)
        order_sql = self._item_order_sql(sort_mode)
        total = int(
            self.backend.execute(
                f"SELECT COUNT(*) AS cnt FROM {item_view} si WHERE {where_sql}",  # nosec B608
                tuple(params),
            ).scalar
            or 0
        )
        if limit == 0:
            return [], total
        rows = self.backend.execute(
            f"""
            SELECT {_READER_ITEM_COLUMNS}
            FROM {item_view} si
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ? OFFSET ?
            """,  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        items = [ScrapedItemRow(**r) for r in rows]
        if include_alert_summary and items:
            summaries = self.get_item_alert_summaries(
                [int(item.id) for item in items],
                watchlist_id=watchlist_id,
            )
            for item in items:
                item.alert_summary = summaries.get(int(item.id))
        return items, total

    # ------------------------
    # Content alert rules and alerts
    # ------------------------
    @staticmethod
    def _validate_content_alert_rule_kind(rule_kind: str) -> str:
        value = str(rule_kind or "").strip().lower()
        if value not in _VALID_CONTENT_ALERT_RULE_KINDS:
            raise ValueError("invalid_content_alert_rule_kind")
        return value

    @staticmethod
    def _validate_content_alert_match_mode(match_mode: str | None) -> str:
        value = str(match_mode or "contains").strip().lower()
        if value not in _VALID_CONTENT_ALERT_MATCH_MODES:
            raise ValueError("invalid_content_alert_match_mode")
        return value

    @staticmethod
    def _validate_content_alert_severity(severity: str | None) -> str:
        value = str(severity or "medium").strip().lower()
        if value not in _VALID_CONTENT_ALERT_SEVERITIES:
            raise ValueError("invalid_content_alert_severity")
        return value

    @staticmethod
    def _validate_content_alert_status(status: str | None) -> str:
        value = str(status or "unread").strip().lower()
        if value not in _VALID_CONTENT_ALERT_STATUSES:
            raise ValueError("invalid_content_alert_status")
        return value

    @staticmethod
    def _json_dict_or_none(value: dict[str, Any] | None, *, field_name: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError(f"{field_name}_must_be_object")
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    @classmethod
    def _validate_content_alert_pattern(cls, rule_kind: str, match_mode: str, pattern: str) -> str:
        clean_pattern = str(pattern or "").strip()
        if not clean_pattern:
            raise ValueError("content_alert_pattern_required")
        if rule_kind == "regex" or match_mode == "regex":
            if _looks_like_nested_quantifier(clean_pattern):
                raise ValueError("unsafe_content_alert_regex")
            try:
                re.compile(clean_pattern)
            except re.error as exc:
                raise ValueError("invalid_content_alert_regex") from exc
        return clean_pattern

    def create_content_alert_rule(
        self,
        *,
        watchlist_id: int,
        name: str,
        rule_kind: str,
        pattern: str,
        match_mode: str | None = "contains",
        severity: str | None = "medium",
        enabled: bool = True,
        classification: str | None = None,
        descriptor: str | None = None,
        entity_type: str | None = None,
        source_constraints: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> WatchlistContentAlertRuleRow:
        self.get_watchlist(int(watchlist_id))
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("content_alert_rule_name_required")
        clean_kind = self._validate_content_alert_rule_kind(rule_kind)
        clean_match_mode = self._validate_content_alert_match_mode(
            "regex" if clean_kind == "regex" and match_mode in (None, "contains") else match_mode
        )
        clean_pattern = self._validate_content_alert_pattern(clean_kind, clean_match_mode, pattern)
        clean_severity = self._validate_content_alert_severity(severity)
        source_constraints_json = self._json_dict_or_none(
            source_constraints,
            field_name="source_constraints",
        )
        parse_alert_expiry(metadata)
        metadata_json = self._json_dict_or_none(metadata, field_name="metadata")
        now = _utcnow_iso()
        res = self._execute_insert(
            """
            INSERT INTO watchlist_content_alert_rules (
                user_id, watchlist_id, name, enabled, rule_kind, match_mode,
                pattern, classification, descriptor, entity_type,
                source_constraints_json, severity, metadata_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.user_id,
                int(watchlist_id),
                clean_name,
                1 if enabled else 0,
                clean_kind,
                clean_match_mode,
                clean_pattern,
                classification,
                descriptor,
                entity_type,
                source_constraints_json,
                clean_severity,
                metadata_json,
                now,
                now,
            ),
        )
        new_id = self._extract_lastrowid(res)
        if not new_id:
            raise RuntimeError("failed_to_create_content_alert_rule")
        return self.get_content_alert_rule(new_id, watchlist_id=int(watchlist_id))

    def get_content_alert_rule(
        self,
        rule_id: int,
        *,
        watchlist_id: int | None = None,
    ) -> WatchlistContentAlertRuleRow:
        where = ["id = ?", "user_id = ?"]
        params: list[Any] = [int(rule_id), self.user_id]
        if watchlist_id is not None:
            where.append("watchlist_id = ?")
            params.append(int(watchlist_id))
        row = self.backend.execute(
            f"""
            SELECT id, user_id, watchlist_id, name, enabled, rule_kind, match_mode,
                   pattern, classification, descriptor, entity_type,
                   source_constraints_json, severity, metadata_json, created_at, updated_at
            FROM watchlist_content_alert_rules
            WHERE {' AND '.join(where)}
            """,  # nosec B608
            tuple(params),
        ).first
        if not row:
            raise KeyError("content_alert_rule_not_found")
        return WatchlistContentAlertRuleRow(**row)

    def list_content_alert_rules(
        self,
        watchlist_id: int,
        *,
        enabled: bool | None = None,
        rule_kind: str | None = None,
        severity: str | None = None,
        q: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[WatchlistContentAlertRuleRow], int]:
        self.get_watchlist(int(watchlist_id))
        where = ["user_id = ?", "watchlist_id = ?"]
        params: list[Any] = [self.user_id, int(watchlist_id)]
        if enabled is not None:
            where.append("enabled = ?")
            params.append(1 if enabled else 0)
        if rule_kind is not None:
            where.append("rule_kind = ?")
            params.append(self._validate_content_alert_rule_kind(rule_kind))
        if severity is not None:
            where.append("severity = ?")
            params.append(self._validate_content_alert_severity(severity))
        if q is not None and q.strip():
            escaped_query = _escape_like_literal(q.strip().lower())
            like_pattern = f"%{escaped_query}%"
            where.append(
                "(LOWER(COALESCE(name, '')) LIKE ? ESCAPE '\\' OR LOWER(COALESCE(pattern, '')) LIKE ? ESCAPE '\\')"
            )
            params.extend([like_pattern, like_pattern])
        where_sql = " AND ".join(where)
        total = int(
            self.backend.execute(
                f"SELECT COUNT(*) AS cnt FROM watchlist_content_alert_rules WHERE {where_sql}",  # nosec B608
                tuple(params),
            ).scalar
            or 0
        )
        rows = self.backend.execute(
            f"""
            SELECT id, user_id, watchlist_id, name, enabled, rule_kind, match_mode,
                   pattern, classification, descriptor, entity_type,
                   source_constraints_json, severity, metadata_json, created_at, updated_at
            FROM watchlist_content_alert_rules
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        return [WatchlistContentAlertRuleRow(**row) for row in rows], total

    def snapshot_content_alert_rules(self, watchlist_id: int) -> tuple[WatchlistContentAlertRuleRow, ...]:
        """Read all enabled rules in one statement, independent of API list pagination."""
        rows = self.backend.execute(
            """
            SELECT r.id, r.user_id, r.watchlist_id, r.name, r.enabled, r.rule_kind, r.match_mode,
                   r.pattern, r.classification, r.descriptor, r.entity_type,
                   r.source_constraints_json, r.severity, r.metadata_json, r.created_at, r.updated_at
            FROM watchlist_content_alert_rules r
            JOIN watchlists w ON w.id = r.watchlist_id AND w.user_id = r.user_id
            WHERE r.user_id = ? AND r.watchlist_id = ? AND r.enabled = ? AND w.deleted_at IS NULL
            ORDER BY r.created_at DESC, r.id DESC
            """,
            (self.user_id, int(watchlist_id), 1),
        ).rows
        return tuple(WatchlistContentAlertRuleRow(**row) for row in rows)

    def update_content_alert_rule(
        self,
        rule_id: int,
        *,
        watchlist_id: int,
        fields: dict[str, Any],
    ) -> WatchlistContentAlertRuleRow:
        current = self.get_content_alert_rule(int(rule_id), watchlist_id=int(watchlist_id))
        if not fields:
            return current
        candidate_kind = current.rule_kind
        candidate_match_mode = current.match_mode
        candidate_pattern = current.pattern
        sets: list[str] = []
        params: list[Any] = []
        for key in ("name", "classification", "descriptor", "entity_type"):
            if key in fields:
                value = fields.get(key)
                if key == "name":
                    value = str(value or "").strip()
                    if not value:
                        raise ValueError("content_alert_rule_name_required")
                sets.append(f"{key} = ?")
                params.append(value)
        if "enabled" in fields:
            sets.append("enabled = ?")
            params.append(1 if bool(fields.get("enabled")) else 0)
        if "rule_kind" in fields:
            candidate_kind = self._validate_content_alert_rule_kind(fields.get("rule_kind"))
            sets.append("rule_kind = ?")
            params.append(candidate_kind)
        if "match_mode" in fields:
            candidate_match_mode = self._validate_content_alert_match_mode(fields.get("match_mode"))
            sets.append("match_mode = ?")
            params.append(candidate_match_mode)
        if "pattern" in fields:
            candidate_pattern = str(fields.get("pattern") or "")
        if "rule_kind" in fields or "match_mode" in fields or "pattern" in fields:
            clean_pattern = self._validate_content_alert_pattern(
                candidate_kind,
                candidate_match_mode,
                candidate_pattern,
            )
            if "pattern" in fields:
                sets.append("pattern = ?")
                params.append(clean_pattern)
        if "severity" in fields:
            sets.append("severity = ?")
            params.append(self._validate_content_alert_severity(fields.get("severity")))
        if "source_constraints" in fields:
            sets.append("source_constraints_json = ?")
            params.append(
                self._json_dict_or_none(
                    fields.get("source_constraints"),
                    field_name="source_constraints",
                )
            )
        if "metadata" in fields:
            parse_alert_expiry(fields.get("metadata"))
            sets.append("metadata_json = ?")
            params.append(self._json_dict_or_none(fields.get("metadata"), field_name="metadata"))
        if sets:
            sets.append("updated_at = ?")
            params.append(_utcnow_iso())
            params.extend([int(rule_id), self.user_id, int(watchlist_id)])
            self.backend.execute(
                f"""
                UPDATE watchlist_content_alert_rules
                SET {', '.join(sets)}
                WHERE id = ? AND user_id = ? AND watchlist_id = ?
                """,  # nosec B608
                tuple(params),
            )
        return self.get_content_alert_rule(int(rule_id), watchlist_id=int(watchlist_id))

    def delete_content_alert_rule(self, rule_id: int, *, watchlist_id: int) -> bool:
        result = self.backend.execute(
            """
            DELETE FROM watchlist_content_alert_rules
            WHERE id = ? AND user_id = ? AND watchlist_id = ?
            """,
            (int(rule_id), self.user_id, int(watchlist_id)),
        )
        return bool(result.rowcount > 0)

    def get_content_alert_by_dedupe_key(self, dedupe_key: str) -> WatchlistContentAlertRow | None:
        row = self.backend.execute(
            """
            SELECT id, user_id, watchlist_id, rule_id, item_id, run_id, job_id, source_id,
                   severity, status, title, snippet, matched_text, evidence_json,
                   dedupe_key, created_at, read_at, dismissed_at
            FROM watchlist_content_alerts
            WHERE user_id = ? AND dedupe_key = ?
            """,
            (self.user_id, str(dedupe_key)),
        ).first
        return WatchlistContentAlertRow(**row) if row else None

    def accept_content_alert_match(
        self,
        *,
        rule: WatchlistContentAlertRuleRow,
        item: ScrapedItemRow,
        snippet: str,
        matched_text: str,
        evidence: dict[str, Any],
    ) -> WatchlistContentAlertRow | None:
        """Only the insert winner may notify. Reject disabled, deleted or unowned rules at write time.

        An edited rule keeps matching with its run snapshot; the edit applies from the next run.
        """
        dedupe_key = f"watchlist_content_alert:{rule.watchlist_id}:{rule.id}:{item.id}"
        row = self.backend.execute(
            """
            INSERT INTO watchlist_content_alerts (
                user_id, watchlist_id, rule_id, item_id, run_id, job_id, source_id,
                severity, status, title, snippet, matched_text, evidence_json, dedupe_key, created_at
            )
            SELECT r.user_id, r.watchlist_id, r.id, i.id, i.run_id, i.job_id, i.source_id,
                   r.severity, 'unread', i.title, ?, ?, ?, ?, ?
            FROM watchlist_content_alert_rules r
            JOIN watchlists w ON w.id = r.watchlist_id AND w.user_id = r.user_id
            JOIN scrape_jobs j ON j.user_id = r.user_id AND j.id = ?
            JOIN scrape_runs sr ON sr.id = ? AND sr.job_id = j.id
            JOIN scraped_items i ON i.job_id = j.id AND i.run_id = sr.id AND i.id = ?
            JOIN sources s ON s.id = i.source_id AND s.user_id = r.user_id
            WHERE r.user_id = ? AND r.watchlist_id = ? AND r.id = ?
              AND r.enabled = ? AND w.deleted_at IS NULL
              AND i.source_id = ?
              AND (
                  j.watchlist_id = w.id
                  OR EXISTS (
                      SELECT 1 FROM reader_watchlist_sources ws
                      WHERE ws.watchlist_id = w.id AND ws.source_id = s.id
                  )
              )
            ON CONFLICT (dedupe_key) DO NOTHING
            RETURNING id, user_id, watchlist_id, rule_id, item_id, run_id, job_id, source_id,
                      severity, status, title, snippet, matched_text, evidence_json,
                      dedupe_key, created_at, read_at, dismissed_at
            """,
            (
                snippet,
                matched_text,
                self._json_dict_or_none(evidence, field_name="evidence"),
                dedupe_key,
                _utcnow_iso(),
                item.job_id,
                item.run_id,
                item.id,
                self.user_id,
                rule.watchlist_id,
                rule.id,
                1,
                item.source_id,
            ),
        ).first
        return WatchlistContentAlertRow(**row) if row else None

    def create_content_alert(
        self,
        *,
        watchlist_id: int,
        rule_id: int,
        item_id: int,
        run_id: int,
        job_id: int,
        source_id: int,
        severity: str,
        title: str | None,
        snippet: str | None,
        matched_text: str | None,
        evidence: dict[str, Any] | None,
        dedupe_key: str,
        status: str = "unread",
    ) -> WatchlistContentAlertRow:
        clean_dedupe_key = str(dedupe_key or "").strip()
        if not clean_dedupe_key:
            raise ValueError("content_alert_dedupe_key_required")
        existing = self.get_content_alert_by_dedupe_key(clean_dedupe_key)
        if existing is not None:
            return existing
        self.get_watchlist(int(watchlist_id))
        self.get_content_alert_rule(int(rule_id), watchlist_id=int(watchlist_id))
        item = self.get_item(int(item_id))
        if (item.run_id, item.job_id, item.source_id) != (int(run_id), int(job_id), int(source_id)):
            raise KeyError("item_not_found")
        # get_item scopes the job. Check the other two parents independently.
        self.get_source(item.source_id)
        if self.get_run(item.run_id).job_id != item.job_id:
            raise KeyError("run_not_found")
        clean_severity = self._validate_content_alert_severity(severity)
        clean_status = self._validate_content_alert_status(status)
        evidence_json = self._json_dict_or_none(evidence or {}, field_name="evidence")
        now = _utcnow_iso()
        read_at = now if clean_status == "read" else None
        dismissed_at = now if clean_status == "dismissed" else None
        res = self._execute_insert(
            """
            INSERT INTO watchlist_content_alerts (
                user_id, watchlist_id, rule_id, item_id, run_id, job_id, source_id,
                severity, status, title, snippet, matched_text, evidence_json,
                dedupe_key, created_at, read_at, dismissed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.user_id,
                int(watchlist_id),
                int(rule_id),
                int(item_id),
                int(run_id),
                int(job_id),
                int(source_id),
                clean_severity,
                clean_status,
                title,
                snippet,
                matched_text,
                evidence_json,
                clean_dedupe_key,
                now,
                read_at,
                dismissed_at,
            ),
        )
        new_id = self._extract_lastrowid(res)
        if not new_id:
            existing_after_conflict = self.get_content_alert_by_dedupe_key(clean_dedupe_key)
            if existing_after_conflict is not None:
                return existing_after_conflict
            raise RuntimeError("failed_to_create_content_alert")
        return self.get_content_alert(new_id, watchlist_id=int(watchlist_id))

    def get_content_alert(
        self,
        alert_id: int,
        *,
        watchlist_id: int | None = None,
    ) -> WatchlistContentAlertRow:
        where = ["id = ?", "user_id = ?"]
        params: list[Any] = [int(alert_id), self.user_id]
        if watchlist_id is not None:
            where.append("watchlist_id = ?")
            params.append(int(watchlist_id))
        row = self.backend.execute(
            f"""
            SELECT id, user_id, watchlist_id, rule_id, item_id, run_id, job_id, source_id,
                   severity, status, title, snippet, matched_text, evidence_json,
                   dedupe_key, created_at, read_at, dismissed_at
            FROM watchlist_content_alerts
            WHERE {' AND '.join(where)}
            """,  # nosec B608
            tuple(params),
        ).first
        if not row:
            raise KeyError("content_alert_not_found")
        return WatchlistContentAlertRow(**row)

    def list_content_alerts(
        self,
        watchlist_id: int | None = None,
        *,
        status: str | None = None,
        severity: str | None = None,
        rule_id: int | None = None,
        source_id: int | None = None,
        item_id: int | None = None,
        q: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[WatchlistContentAlertRow], int]:
        where = ["user_id = ?"]
        params: list[Any] = [self.user_id]
        if watchlist_id is not None:
            self.get_watchlist(int(watchlist_id))
            where.append("watchlist_id = ?")
            params.append(int(watchlist_id))
        if status is not None:
            where.append("status = ?")
            params.append(self._validate_content_alert_status(status))
        if severity is not None:
            where.append("severity = ?")
            params.append(self._validate_content_alert_severity(severity))
        if rule_id is not None:
            where.append("rule_id = ?")
            params.append(int(rule_id))
        if source_id is not None:
            where.append("source_id = ?")
            params.append(int(source_id))
        if item_id is not None:
            where.append("item_id = ?")
            params.append(int(item_id))
        if q is not None and q.strip():
            escaped_query = _escape_like_literal(q.strip().lower())
            like_pattern = f"%{escaped_query}%"
            where.append(
                "("
                "LOWER(COALESCE(title, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(snippet, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(matched_text, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(evidence_json, '')) LIKE ? ESCAPE '\\'"
                ")"
            )
            params.extend([like_pattern, like_pattern, like_pattern, like_pattern])
        where_sql = " AND ".join(where)
        total = int(
            self.backend.execute(
                f"SELECT COUNT(*) AS cnt FROM watchlist_content_alerts WHERE {where_sql}",  # nosec B608
                tuple(params),
            ).scalar
            or 0
        )
        rows = self.backend.execute(
            f"""
            SELECT id, user_id, watchlist_id, rule_id, item_id, run_id, job_id, source_id,
                   severity, status, title, snippet, matched_text, evidence_json,
                   dedupe_key, created_at, read_at, dismissed_at
            FROM watchlist_content_alerts
            WHERE {where_sql}
            ORDER BY created_at DESC, id DESC
            LIMIT ? OFFSET ?
            """,  # nosec B608
            tuple(params + [limit, offset]),
        ).rows
        return [WatchlistContentAlertRow(**row) for row in rows], total

    def list_content_alerts_for_items(
        self,
        watchlist_id: int,
        item_ids: list[int],
        *,
        limit: int = 1000,
    ) -> dict[int, list[WatchlistContentAlertRow]]:
        self.get_watchlist(int(watchlist_id))
        unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids))
        if not unique_ids:
            return {}
        placeholders = ",".join("?" for _ in unique_ids)
        rows = self.backend.execute(
            f"""
            SELECT id, user_id, watchlist_id, rule_id, item_id, run_id, job_id, source_id,
                   severity, status, title, snippet, matched_text, evidence_json,
                   dedupe_key, created_at, read_at, dismissed_at
            FROM watchlist_content_alerts
            WHERE user_id = ?
              AND watchlist_id = ?
              AND item_id IN ({placeholders})
            ORDER BY item_id ASC, created_at ASC, id ASC
            LIMIT ?
            """,  # nosec B608
            (self.user_id, int(watchlist_id), *unique_ids, max(1, int(limit))),
        ).rows
        grouped: dict[int, list[WatchlistContentAlertRow]] = {}
        for row in rows:
            alert = WatchlistContentAlertRow(**row)
            grouped.setdefault(int(alert.item_id), []).append(alert)
        return grouped

    def record_content_alert_notification(
        self, alert_id: int, *, watchlist_id: int, outcome: str
    ) -> WatchlistContentAlertRow:
        """Persist only the local notifier decision, preserving evidence and inbox review state."""
        current = self.get_content_alert(alert_id, watchlist_id=watchlist_id)
        evidence = json.loads(current.evidence_json or "{}")
        if outcome not in ("logged", "failed", "skipped", "batched", "error", "snoozed"):
            outcome = "unknown"
        evidence["notification"] = {"outcome": outcome, "recorded_at": _utcnow_iso()}
        evidence_json = self._json_dict_or_none(evidence, field_name="evidence")
        self.backend.execute(
            """
            UPDATE watchlist_content_alerts SET evidence_json = ?
            WHERE id = ? AND user_id = ? AND watchlist_id = ?
            """,
            (evidence_json, int(alert_id), self.user_id, int(watchlist_id)),
        )
        return replace(current, evidence_json=evidence_json)

    def update_content_alert(
        self,
        alert_id: int,
        *,
        watchlist_id: int,
        fields: dict[str, Any],
    ) -> WatchlistContentAlertRow:
        current = self.get_content_alert(int(alert_id), watchlist_id=int(watchlist_id))
        if not fields:
            return current
        sets: list[str] = []
        params: list[Any] = []
        if "status" in fields:
            clean_status = self._validate_content_alert_status(fields.get("status"))
            now = _utcnow_iso()
            sets.append("status = ?")
            params.append(clean_status)
            if clean_status == "read":
                sets.append("read_at = COALESCE(read_at, ?)")
                params.append(now)
                sets.append("dismissed_at = NULL")
            elif clean_status == "dismissed":
                sets.append("read_at = COALESCE(read_at, ?)")
                params.append(now)
                sets.append("dismissed_at = COALESCE(dismissed_at, ?)")
                params.append(now)
            else:
                sets.append("read_at = NULL")
                sets.append("dismissed_at = NULL")
        if sets:
            params.extend([int(alert_id), self.user_id, int(watchlist_id)])
            self.backend.execute(
                f"""
                UPDATE watchlist_content_alerts
                SET {', '.join(sets)}
                WHERE id = ? AND user_id = ? AND watchlist_id = ?
                """,  # nosec B608
                tuple(params),
            )
        return self.get_content_alert(int(alert_id), watchlist_id=int(watchlist_id))

    def mark_all_content_alerts_read(
        self,
        watchlist_id: int | None = None,
        *,
        severity: str | None = None,
        rule_id: int | None = None,
        source_id: int | None = None,
        q: str | None = None,
    ) -> int:
        where = ["user_id = ?", "status = 'unread'"]
        params: list[Any] = [self.user_id]
        if watchlist_id is not None:
            self.get_watchlist(int(watchlist_id))
            where.append("watchlist_id = ?")
            params.append(int(watchlist_id))
        if severity is not None:
            where.append("severity = ?")
            params.append(self._validate_content_alert_severity(severity))
        if rule_id is not None:
            where.append("rule_id = ?")
            params.append(int(rule_id))
        if source_id is not None:
            where.append("source_id = ?")
            params.append(int(source_id))
        if q is not None and q.strip():
            escaped_query = _escape_like_literal(q.strip().lower())
            like_pattern = f"%{escaped_query}%"
            where.append(
                "("
                "LOWER(COALESCE(title, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(snippet, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(matched_text, '')) LIKE ? ESCAPE '\\' OR "
                "LOWER(COALESCE(evidence_json, '')) LIKE ? ESCAPE '\\'"
                ")"
            )
            params.extend([like_pattern, like_pattern, like_pattern, like_pattern])
        now = _utcnow_iso()
        res = self.backend.execute(
            f"""
            UPDATE watchlist_content_alerts
            SET status = 'read',
                read_at = COALESCE(read_at, ?),
                dismissed_at = NULL
            WHERE {' AND '.join(where)}
            """,  # nosec B608
            (now, *params),
        )
        return int(res.rowcount or 0)

    def get_item_smart_counts(
        self,
        *,
        run_id: int | None = None,
        job_id: int | None = None,
        source_id: int | None = None,
        group_id: int | None = None,
        status: str | None = None,
        search: str | None = None,
        since: str | None = None,
        until: str | None = None,
        watchlist_id: int | None = None,
        has_alert: bool | None = None,
        alert_status: str | None = None,
        alert_severity: str | None = None,
        alert_rule_id: int | None = None,
        is_read: bool | None = None,
        reviewed: bool | None = None,
        queued_for_briefing: bool | None = None,
        queue_run_id: int | None = None,
        today_since: str | None = None,
        include_noise: bool | None = None,
    ) -> dict[str, int]:
        item_view = self._reader_item_view(run_id, job_id)
        where, params = self._item_filters(
            run_id=run_id,
            job_id=job_id,
            source_id=source_id,
            group_id=group_id,
            include_noise=include_noise,
            watchlist_id=watchlist_id,
            status=status,
            reviewed=reviewed,
            is_read=is_read,
            queued_for_briefing=queued_for_briefing,
            search=search,
            since=since,
            until=until,
            has_alert=has_alert,
            alert_status=alert_status,
            alert_severity=alert_severity,
            alert_rule_id=alert_rule_id,
        )

        today_cutoff = today_since
        if not today_cutoff:
            utc_now = datetime.now(timezone.utc)
            today_cutoff = utc_now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
        where_sql = " AND ".join(where)
        row = self.backend.execute(
            f"""
            SELECT
              COUNT(*) AS all_count,
              COALESCE(SUM(CASE WHEN si.created_at >= ? THEN 1 ELSE 0 END), 0) AS today_count,
              COALESCE(SUM(CASE WHEN si.created_at >= ? AND si.is_read = FALSE AND {_READER_ELIGIBLE} THEN 1 ELSE 0 END), 0) AS today_unread_count,
              COALESCE(SUM(CASE WHEN si.is_read = FALSE AND {_READER_ELIGIBLE} THEN 1 ELSE 0 END), 0) AS unread_count,
              COALESCE(SUM(CASE WHEN si.reviewed = 1 THEN 1 ELSE 0 END), 0) AS reviewed_count,
              COALESCE(SUM(CASE WHEN si.queued_for_briefing = 1 AND
                  (CAST(? AS BIGINT) IS NULL OR si.run_id = ? OR EXISTS (
                       SELECT 1 FROM reader_delivery_provenance p
                       WHERE p.user_id = si.owner_id AND p.entry_uid = si.uid AND p.run_id = ?)) THEN 1 ELSE 0 END), 0) AS queued_count
            FROM {item_view} si
            WHERE {where_sql}
            """,  # nosec B608
            (today_cutoff, today_cutoff, queue_run_id, queue_run_id, queue_run_id, *params),
        ).first
        return {
            "all": int((row or {}).get("all_count") or 0),
            "today": int((row or {}).get("today_count") or 0),
            "today_unread": int((row or {}).get("today_unread_count") or 0),
            "unread": int((row or {}).get("unread_count") or 0),
            "reviewed": int((row or {}).get("reviewed_count") or 0),
            "queued": int((row or {}).get("queued_count") or 0),
        }

    def get_items_by_ids(self, item_ids: list[int]) -> list[ScrapedItemRow]:
        if not item_ids:
            return []
        placeholders = ",".join("?" for _ in item_ids)
        rows = self.backend.execute(
            f"""
            SELECT {_READER_ITEM_COLUMNS}
            FROM reader_items si
            WHERE si.id IN ({placeholders}) AND si.owner_id = ?
            """,  # nosec B608
            tuple(item_ids + [self.user_id]),
        ).rows
        return [ScrapedItemRow(**r) for r in rows]

    def _get_watchlist_items_by_ids(
        self, *, watchlist_id: int, item_ids: list[int], reader_only: bool = False
    ) -> list[ScrapedItemRow]:
        if not item_ids:
            return []
        unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        scope = self._watchlist_item_scope()
        if reader_only:
            scope += " AND " + _READER_ELIGIBLE
        rows = self.backend.execute(
            f"""
            SELECT {_READER_ITEM_COLUMNS}
            FROM reader_items si
            WHERE si.id IN ({placeholders}) AND si.owner_id = ? AND {scope}
            """,  # nosec B608
            tuple(unique_ids + [self.user_id, int(watchlist_id), int(watchlist_id)]),
        ).rows
        by_id = {int(row["id"]): ScrapedItemRow(**row) for row in rows}
        return [by_id[item_id] for item_id in unique_ids if item_id in by_id]

    @staticmethod
    def _item_patch_changes(
        row: ScrapedItemRow,
        *,
        reviewed: bool | None = None,
        is_read: bool | None = None,
        status: str | None = None,
        queued_for_briefing: bool | None = None,
    ) -> bool:
        if is_read is not None and row.is_read != is_read:
            return True
        if reviewed is not None and bool(row.reviewed) != bool(reviewed):
            return True
        if status is not None and str(row.status) != str(status):
            return True
        return queued_for_briefing is not None and bool(row.queued_for_briefing) != bool(queued_for_briefing)

    def _apply_item_flags(
        self,
        rows: list[ScrapedItemRow],
        read_handler: Callable[..., dict[str, Any]] | None,
        **patch: Any,
    ) -> dict[str, Any]:
        """Pass already scoped legacy read requests to the linked transition service."""
        if rows and read_handler is not None and patch.get("is_read") is not None:
            return read_handler(rows, **patch)
        with self.transaction() as conn:
            return ReaderState(self, conn).apply_flags(rows, **patch)

    def batch_update_items(
        self,
        *,
        watchlist_id: int,
        item_ids: list[int] | None = None,
        versions: dict[int, dict[str, Any]] | None = None,
        read_handler: Callable[..., dict[str, Any]] | None = None,
        scope: dict[str, Any] | None = None,
        reviewed: bool | None = None,
        is_read: bool | None = None,
        status: str | None = None,
        queued_for_briefing: bool | None = None,
        limit: int = 500,
    ) -> dict[str, Any]:
        self.get_watchlist(int(watchlist_id))
        if not item_ids and scope is None:
            raise ValueError("batch_update_scope_required")
        if item_ids and scope is not None:
            raise ValueError("batch_update_scope_ambiguous")
        if scope is not None and reviewed is not None:
            raise ReaderConflict("review_requires_explicit_entries")
        if is_read is None and reviewed is None and status is None and queued_for_briefing is None:
            raise ValueError("batch_update_patch_required")
        capped_limit = max(1, int(limit))
        failed_ids: list[int] = []
        capped = False

        if item_ids is not None:
            unique_ids = list(dict.fromkeys(int(item_id) for item_id in item_ids))
            process_ids = unique_ids[:capped_limit]
            capped = len(unique_ids) > capped_limit
            rows = self._get_watchlist_items_by_ids(
                watchlist_id=int(watchlist_id),
                item_ids=process_ids,
                reader_only=is_read is not None,
            )
            found_ids = {int(row.id) for row in rows}
            failed_ids = [item_id for item_id in process_ids if item_id not in found_ids]
        else:
            clean_scope = self._normalize_item_filter_payload(
                scope,
                watchlist_id=int(watchlist_id),
                allow_smart_filter=False,
            )
            rows, _ = self.list_items(
                run_id=clean_scope.get("run_id"),
                job_id=clean_scope.get("job_id"),
                source_id=clean_scope.get("source_id"),
                group_id=clean_scope.get("group_id"),
                status=clean_scope.get("status"),
                reviewed=clean_scope.get("reviewed"),
                is_read=clean_scope.get("is_read"),
                reader_only=is_read is not None,
                queued_for_briefing=clean_scope.get("queued_for_briefing"),
                search=clean_scope.get("search") or clean_scope.get("q"),
                since=clean_scope.get("since"),
                until=clean_scope.get("until"),
                watchlist_id=int(watchlist_id),
                has_alert=clean_scope.get("has_alert"),
                alert_status=clean_scope.get("alert_status"),
                alert_severity=clean_scope.get("alert_severity"),
                alert_rule_id=clean_scope.get("alert_rule_id"),
                limit=capped_limit + 1,
                offset=0,
            )
            capped = len(rows) > capped_limit
            rows = rows[:capped_limit]

        matched_ids = [int(row.id) for row in rows]
        by_uid = {row.uid: row.id for row in rows}
        result = self._apply_item_flags(
            rows,
            read_handler,
            is_read=is_read,
            reviewed=reviewed,
            status=status,
            queued_for_briefing=queued_for_briefing,
            versions=versions or {},
            live_scope=scope is not None,
            capped=capped,
        )
        changed_ids = [by_uid[uid] for uid in result["changed"]]
        unchanged_ids = [by_uid[uid] for uid in result["unchanged"]]

        return {
            **({"read_result": result["read_result"]} if "read_result" in result else {}),
            "matched": len(matched_ids),
            "changed": len(changed_ids),
            "unchanged": len(unchanged_ids),
            "failed": len(failed_ids),
            "matched_ids": matched_ids,
            "changed_ids": changed_ids,
            "unchanged_ids": unchanged_ids,
            "failed_ids": failed_ids,
            "capped": capped,
            "exhausted": not capped,
            "limit": capped_limit,
        }

    def update_item_flags(
        self,
        item_id: int,
        *,
        expected: ScrapedItemRow | None = None,
        read_handler: Callable[..., dict[str, Any]] | None = None,
        version: dict[str, Any] | None = None,
        reviewed: bool | None = None,
        is_read: bool | None = None,
        status: str | None = None,
        queued_for_briefing: bool | None = None,
    ) -> ScrapedItemRow:
        """Make the same explicit decision as a one-entry batch, preserving queue state."""
        row = expected if expected is not None else self.get_item(item_id)
        if row.id != item_id:
            raise KeyError("item_not_found")
        result = self._apply_item_flags(
            [row],
            read_handler,
            is_read=is_read,
            reviewed=reviewed,
            status=status,
            queued_for_briefing=queued_for_briefing,
            versions={item_id: version} if version is not None else None,
        )
        updated = self.get_item(item_id)
        updated.read_result = result.get("read_result")
        return updated

    def update_run(
        self,
        run_id: int,
        *,
        status: str | None = None,
        finished_at: str | None = None,
        stats_json: str | None = None,
        error_msg: str | None = None,
        log_path: str | None = None,
        connection: Any = None,
    ) -> RunRow:
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if finished_at is not None:
            fields.append("finished_at = ?")
            params.append(finished_at)
        if stats_json is not None:
            fields.append("stats_json = ?")
            params.append(stats_json)
        if error_msg is not None:
            fields.append("error_msg = ?")
            params.append(error_msg)
        if log_path is not None:
            fields.append("log_path = ?")
            params.append(log_path)
        if not fields:
            return self.get_run(run_id, connection=connection)
        with (self.transaction() if connection is None else contextlib.nullcontext(connection)) as conn:
            next_reader_sequence(self, conn, require_ready=False)
            result = self.backend.execute(
                (
                    f"UPDATE scrape_runs SET {', '.join(fields)} "  # nosec B608
                    "WHERE id = ? AND user_id = ? AND EXISTS (SELECT 1 FROM reader_active_runs r "
                    "WHERE r.id = scrape_runs.id AND r.user_id = scrape_runs.user_id "
                    "AND r.job_id = scrape_runs.job_id AND r.monitor_uid = scrape_runs.monitor_uid)"
                ),
                (*params, run_id, self.user_id),
                connection=conn,
            )
            if not result.rowcount:
                raise KeyError("run_not_found")
        return self.get_run(run_id, connection=connection)

    # ------------------------
    # RSS item-level dedup helpers
    # ------------------------
    def has_seen_item(self, source_id: int, item_key: str) -> bool:
        """Check the dedupe key and owner together without reloading source tags."""
        row = self.backend.execute(
            """
            SELECT EXISTS (
                SELECT 1 FROM source_seen_items WHERE source_id = s.id AND source_uid = s.uid AND item_key = ?
            ) AS seen
            FROM sources s WHERE s.id = ? AND s.user_id = ?
            """,
            (item_key, int(source_id), self.user_id),
        ).first
        if not row:
            raise KeyError("source_not_found")
        return bool(row["seen"])

    def mark_seen_item(
        self,
        source_id: int,
        item_key: str,
        *,
        etag: str | None = None,
        last_modified: str | None = None,
        seen_at: str | None = None,
        source_uid: str | None = None,
        run_id: int | None = None,
        subscription_id: int | None = None,
    ) -> None:
        """Check the originating run or still-live WebSub subscription before deduplication."""
        ts = seen_at or _utcnow_iso()
        with self.transaction() as conn:
            next_reader_sequence(self, conn, require_ready=False)
            if run_id is not None:
                self._require_live_run(conn, run_id, source_id=source_id, source_uid=source_uid)
            # Unqualified calls are compatible only before a key has been recycled.
            result = self.backend.execute(
                """
                INSERT INTO source_seen_items (
                    source_id, source_uid, item_key, etag, last_modified, first_seen_at, last_seen_at
                )
                SELECT s.id, s.uid, ?, ?, ?, ?, ? FROM sources s
                WHERE s.id = ? AND s.uid = COALESCE(?, s.uid) AND s.user_id = ?
                  AND (CAST(? AS BIGINT) IS NOT NULL OR
                       EXISTS (SELECT 1 FROM feed_websub_subscriptions sub
                               WHERE sub.id = ? AND sub.source_id = s.id AND sub.user_id = s.user_id)
                       OR (CAST(? AS BIGINT) IS NULL AND NOT EXISTS (
                           SELECT 1 FROM reader_invalidations x
                           WHERE x.source_id = s.id AND x.user_id = s.user_id)))
                ON CONFLICT(source_id, item_key) DO UPDATE SET
                    source_uid = excluded.source_uid,
                    etag = CASE WHEN source_seen_items.source_uid = excluded.source_uid
                        THEN COALESCE(excluded.etag, source_seen_items.etag) ELSE excluded.etag END,
                    last_modified = CASE WHEN source_seen_items.source_uid = excluded.source_uid
                        THEN COALESCE(excluded.last_modified, source_seen_items.last_modified)
                        ELSE excluded.last_modified END,
                    first_seen_at = CASE WHEN source_seen_items.source_uid = excluded.source_uid
                        THEN source_seen_items.first_seen_at ELSE excluded.first_seen_at END,
                    last_seen_at = excluded.last_seen_at
                """,
                (item_key, etag, last_modified, ts, ts, source_id, source_uid, self.user_id,
                 run_id, subscription_id, subscription_id),
                connection=conn,
            )
            if not result.rowcount:
                raise KeyError("source_not_found")

    def list_seen_item_keys(self, source_id: int, *, limit: int | None = None) -> list[str]:
        source_uid = self.get_source(source_id).uid
        sql = "SELECT item_key FROM source_seen_items WHERE source_uid = ? AND source_id = ? ORDER BY last_seen_at DESC"
        params: tuple[Any, ...] = (source_uid, source_id)
        if isinstance(limit, int) and limit > 0:
            sql = sql + " LIMIT ?"
            params = (source_uid, source_id, limit)
        rows = self.backend.execute(sql, params).rows
        keys: list[str] = []
        for r in rows:
            k = r.get("item_key")
            if isinstance(k, str) and k:
                keys.append(k)
        return keys

    def get_seen_item_stats(self, source_id: int) -> dict[str, Any]:
        source_uid = self.get_source(source_id).uid
        row = self.backend.execute(
            "SELECT COUNT(*) AS seen_count, MAX(last_seen_at) AS latest_seen_at "
            "FROM source_seen_items WHERE source_uid = ? AND source_id = ?",
            (source_uid, source_id),
        ).first
        if not row:
            return {"seen_count": 0, "latest_seen_at": None}
        try:
            count_val = int(row.get("seen_count") or 0)
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            count_val = 0
        latest_seen_at = None
        try:
            latest_seen_at = row.get("latest_seen_at")
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            latest_seen_at = None
        return {"seen_count": count_val, "latest_seen_at": latest_seen_at}

    def clear_seen_items(self, source_id: int) -> int:
        source_uid = self.get_source(source_id).uid
        row = self.backend.execute(
            "SELECT COUNT(*) AS cnt FROM source_seen_items WHERE source_uid = ? AND source_id = ?",
            (source_uid, source_id),
        ).first
        try:
            before_count = int((row or {}).get("cnt") or 0)
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            before_count = 0
        self.backend.execute(
            "DELETE FROM source_seen_items WHERE source_uid = ? AND source_id = ?",
            (source_uid, source_id),
        )
        return before_count

    def reset_source_backoff_state(self, source_id: int) -> bool:
        result = self.backend.execute(
            "UPDATE sources SET defer_until = NULL, consec_not_modified = 0, consec_errors = 0 WHERE id = ? AND user_id = ?",
            (source_id, self.user_id),
        )
        try:
            return int(getattr(result, "rowcount", 0) or 0) > 0
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            return False

    # ------------------------
    # Claim cluster subscriptions
    # ------------------------
    def add_watchlist_cluster(self, job_id: int, cluster_id: int) -> None:
        # Guard against cross-user subscription writes in shared-backend modes.
        self.get_job(int(job_id))
        ts = _utcnow_iso()
        self.backend.execute(
            "INSERT INTO watchlist_clusters (job_id, cluster_id, created_at) "
            "VALUES (?, ?, ?) ON CONFLICT(job_id, cluster_id) DO NOTHING",
            (int(job_id), int(cluster_id), ts),
        )

    def remove_watchlist_cluster(self, job_id: int, cluster_id: int) -> bool:
        result = self.backend.execute(
            (
                "DELETE FROM watchlist_clusters "
                "WHERE job_id = ? AND cluster_id = ? "
                "AND job_id IN (SELECT id FROM scrape_jobs WHERE user_id = ?)"
            ),
            (int(job_id), int(cluster_id), self.user_id),
        )
        try:
            return int(getattr(result, "rowcount", 0) or 0) > 0
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            return False

    def list_watchlist_clusters(self, job_id: int) -> list[dict[str, Any]]:
        rows = self.backend.execute(
            """
            SELECT wc.cluster_id, wc.created_at
            FROM watchlist_clusters wc
            JOIN scrape_jobs sj ON sj.id = wc.job_id
            WHERE wc.job_id = ? AND sj.user_id = ?
            ORDER BY wc.created_at DESC
            """,
            (int(job_id), self.user_id),
        ).rows
        return [dict(r) for r in rows or []]

    def list_watchlist_cluster_subscriptions(
        self,
        *,
        cluster_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        sql = (
            "SELECT wc.job_id, wc.cluster_id, wc.created_at "
            "FROM watchlist_clusters wc "
            "JOIN scrape_jobs sj ON sj.id = wc.job_id "
            "WHERE sj.user_id = ?"
        )
        params: list[Any] = [self.user_id]
        if cluster_ids:
            placeholders = ",".join("?" * len(cluster_ids))
            sql += f" AND wc.cluster_id IN ({placeholders})"
            params.extend(int(cid) for cid in cluster_ids)
        sql += " ORDER BY wc.created_at DESC"
        rows = self.backend.execute(sql, tuple(params)).rows
        return [dict(r) for r in rows or []]

    def list_watchlist_cluster_counts(
        self,
        *,
        cluster_ids: list[int] | None = None,
    ) -> dict[int, int]:
        sql = (
            "SELECT wc.cluster_id, COUNT(*) AS cnt "
            "FROM watchlist_clusters wc "
            "JOIN scrape_jobs sj ON sj.id = wc.job_id "
            "WHERE sj.user_id = ?"
        )
        params: list[Any] = [self.user_id]
        if cluster_ids:
            placeholders = ",".join("?" * len(cluster_ids))
            sql += f" AND wc.cluster_id IN ({placeholders})"
            params.extend(int(cid) for cid in cluster_ids)
        sql += " GROUP BY wc.cluster_id"
        rows = self.backend.execute(sql, tuple(params)).rows
        counts: dict[int, int] = {}
        for row in rows or []:
            try:
                cluster_id = int(row["cluster_id"])
                counts[cluster_id] = int(row.get("cnt") or 0)
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                continue
        return counts

    # ------------------------
    # Onboarding telemetry
    # ------------------------
    _ONBOARDING_EVENT_TYPES: set[str] = {
        "quick_setup_opened",
        "quick_setup_step_completed",
        "quick_setup_cancelled",
        "quick_setup_completed",
        "quick_setup_failed",
        "quick_setup_preview_loaded",
        "quick_setup_preview_failed",
        "quick_setup_test_run_triggered",
        "quick_setup_test_run_failed",
        "quick_setup_first_run_succeeded",
        "quick_setup_first_output_succeeded",
        "guided_tour_started",
        "guided_tour_step_viewed",
        "guided_tour_completed",
        "guided_tour_dismissed",
        "guided_tour_resumed",
        "starter_pack_applied",
    }

    @staticmethod
    def _median(values: list[float]) -> float:
        if not values:
            return 0.0
        sorted_values = sorted(values)
        mid = len(sorted_values) // 2
        if len(sorted_values) % 2 == 1:
            return float(sorted_values[mid])
        return (float(sorted_values[mid - 1]) + float(sorted_values[mid])) / 2.0

    def record_onboarding_event(
        self,
        *,
        session_id: str,
        event_type: str,
        event_at: str | None,
        details: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Validate and persist a single onboarding telemetry event for the current user."""
        normalized_session = str(session_id or "").strip()
        if not normalized_session:
            return {"accepted": False, "code": "session_id_required"}

        normalized_event_type = str(event_type or "").strip().lower()
        if not normalized_event_type:
            return {"accepted": False, "code": "event_type_required"}
        if normalized_event_type not in self._ONBOARDING_EVENT_TYPES:
            return {"accepted": False, "code": "event_type_invalid"}

        parsed_event_at = self._parse_iso_utc(event_at)
        if event_at is not None and parsed_event_at is None:
            return {"accepted": False, "code": "event_at_invalid"}
        if parsed_event_at is None:
            parsed_event_at = datetime.now(timezone.utc)

        details_payload: dict[str, Any] = {}
        if details is not None:
            if not isinstance(details, dict):
                return {"accepted": False, "code": "details_invalid"}
            details_payload = details

        now_iso = _utcnow_iso()
        self.backend.execute(
            """
            INSERT INTO watchlist_onboarding_events (
                user_id,
                session_id,
                event_type,
                event_at,
                details_json,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                self.user_id,
                normalized_session[:128],
                normalized_event_type,
                parsed_event_at.isoformat(),
                json.dumps(details_payload, ensure_ascii=False),
                now_iso,
            ),
        )
        return {"accepted": True, "code": None}

    def summarize_onboarding_events(
        self,
        *,
        since: str | None = None,
        until: str | None = None,
    ) -> dict[str, Any]:
        """Summarize events in the inclusive window. Each conversion requires both stages
        in the same session within that window. Stage counters count each stage independently.
        """
        parsed_since = self._parse_iso_utc(since)
        parsed_until = self._parse_iso_utc(until)
        since_iso = parsed_since.isoformat() if parsed_since else None
        until_iso = parsed_until.isoformat() if parsed_until else None

        sql = (
            "SELECT session_id, event_type, event_at "
            "FROM watchlist_onboarding_events WHERE user_id = ?"
        )
        params: list[Any] = [self.user_id]
        if since_iso:
            sql += " AND event_at >= ?"
            params.append(since_iso)
        if until_iso:
            sql += " AND event_at <= ?"
            params.append(until_iso)
        sql += " ORDER BY event_at ASC"
        rows = self.backend.execute(sql, tuple(params)).rows

        counters: dict[str, int] = {event_type: 0 for event_type in self._ONBOARDING_EVENT_TYPES}
        sessions: set[str] = set()
        session_events: dict[str, dict[str, datetime | None]] = {}

        for row in rows or []:
            session_id = str(row.get("session_id") or "").strip()
            if not session_id:
                continue
            event_type = str(row.get("event_type") or "").strip().lower()
            parsed_event_at = self._parse_iso_utc(row.get("event_at"))
            if not parsed_event_at:
                continue

            sessions.add(session_id)
            counters[event_type] = counters.get(event_type, 0) + 1

            event_record = session_events.setdefault(
                session_id,
                {
                    "opened_at": None,
                    "completed_at": None,
                    "first_run_at": None,
                    "first_output_at": None,
                },
            )
            if event_type == "quick_setup_opened" and event_record["opened_at"] is None:
                event_record["opened_at"] = parsed_event_at
            elif event_type == "quick_setup_completed" and event_record["completed_at"] is None:
                event_record["completed_at"] = parsed_event_at
            elif event_type == "quick_setup_first_run_succeeded" and event_record["first_run_at"] is None:
                event_record["first_run_at"] = parsed_event_at
            elif (
                event_type == "quick_setup_first_output_succeeded"
                and event_record["first_output_at"] is None
            ):
                event_record["first_output_at"] = parsed_event_at

        opened_sessions = 0
        completed_sessions = 0
        opened_and_completed_sessions = 0
        completed_with_run = 0
        completed_with_output = 0
        first_run_sessions = 0
        first_output_sessions = 0
        setup_durations: list[float] = []
        first_run_durations: list[float] = []
        first_output_durations: list[float] = []

        for event_record in session_events.values():
            opened_at = event_record.get("opened_at")
            completed_at = event_record.get("completed_at")
            first_run_at = event_record.get("first_run_at")
            first_output_at = event_record.get("first_output_at")

            if opened_at is not None:
                opened_sessions += 1
            if completed_at is not None:
                completed_sessions += 1
                opened_and_completed_sessions += opened_at is not None
                completed_with_run += first_run_at is not None
                completed_with_output += first_output_at is not None
            if first_run_at is not None:
                first_run_sessions += 1
            if first_output_at is not None:
                first_output_sessions += 1

            if opened_at is not None and completed_at is not None and completed_at >= opened_at:
                setup_durations.append((completed_at - opened_at).total_seconds())
            if opened_at is not None and first_run_at is not None and first_run_at >= opened_at:
                first_run_durations.append((first_run_at - opened_at).total_seconds())
            if opened_at is not None and first_output_at is not None and first_output_at >= opened_at:
                first_output_durations.append((first_output_at - opened_at).total_seconds())

        counters["sessions"] = len(sessions)
        counters["users"] = 1 if sessions else 0
        counters["setup_completed_sessions"] = completed_sessions
        counters["first_run_success_sessions"] = first_run_sessions
        counters["first_output_success_sessions"] = first_output_sessions

        rates = {
            "setup_completion_rate": (
                opened_and_completed_sessions / opened_sessions if opened_sessions > 0 else 0.0
            ),
            "first_run_success_rate": (
                completed_with_run / completed_sessions
                if completed_sessions > 0
                else 0.0
            ),
            "first_output_success_rate": (
                completed_with_output / completed_sessions
                if completed_sessions > 0
                else 0.0
            ),
        }

        timings = {
            "median_seconds_to_setup_completion": self._median(setup_durations),
            "median_seconds_to_first_run_success": self._median(first_run_durations),
            "median_seconds_to_first_output_success": self._median(first_output_durations),
        }

        return {
            "counters": counters,
            "rates": rates,
            "timings": timings,
            "since": since,
            "until": until,
        }

    def list_completed_run_ids(
        self,
        *,
        since: str | None = None,
        until: str | None = None,
    ) -> list[int]:
        parsed_since = self._parse_iso_utc(since)
        parsed_until = self._parse_iso_utc(until)
        since_iso = parsed_since.isoformat() if parsed_since else None
        until_iso = parsed_until.isoformat() if parsed_until else None

        sql = (
            "SELECT sr.id AS run_id "
            "FROM scrape_runs sr "
            "JOIN scrape_jobs sj ON sj.id = sr.job_id AND sj.uid = sr.monitor_uid AND sj.user_id = sr.user_id "
            "WHERE sj.user_id = ? AND LOWER(sr.status) = 'completed'"
        )
        params: list[Any] = [self.user_id]
        if since_iso:
            sql += " AND COALESCE(sr.finished_at, sr.started_at) >= ?"
            params.append(since_iso)
        if until_iso:
            sql += " AND COALESCE(sr.finished_at, sr.started_at) <= ?"
            params.append(until_iso)
        rows = self.backend.execute(sql, tuple(params)).rows

        run_ids: list[int] = []
        for row in rows or []:
            try:
                run_ids.append(int(row["run_id"]))
            except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                continue
        return run_ids

    # ------------------------
    # IA experiment telemetry
    # ------------------------
    @staticmethod
    def _parse_iso_utc(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            raw = str(value).strip()
            if not raw:
                return None
            if raw.endswith("Z"):
                raw = f"{raw[:-1]}+00:00"
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            return None

    def record_ia_experiment_event(
        self,
        *,
        variant: str,
        session_id: str,
        previous_tab: str | None,
        current_tab: str,
        transitions: int,
        visited_tabs: list[str] | None,
        first_seen_at: str | None,
        last_seen_at: str | None,
    ) -> bool:
        normalized_session = str(session_id or "").strip()
        if not normalized_session:
            return False

        normalized_variant = "experimental" if str(variant or "").strip().lower() == "experimental" else "baseline"
        normalized_current_tab = str(current_tab or "").strip().lower()[:64] or "unknown"
        normalized_previous_tab = str(previous_tab or "").strip().lower()[:64] or None
        now_iso = _utcnow_iso()

        tab_set: set[str] = set()
        normalized_visited_tabs: list[str] = []
        for raw_tab in visited_tabs or []:
            tab = str(raw_tab or "").strip().lower()
            if not tab or tab in tab_set:
                continue
            tab_set.add(tab)
            normalized_visited_tabs.append(tab[:64])
            if len(normalized_visited_tabs) >= 64:
                break
        if normalized_current_tab not in tab_set and len(normalized_visited_tabs) < 64:
            tab_set.add(normalized_current_tab)
            normalized_visited_tabs.append(normalized_current_tab)
        if (
            normalized_previous_tab
            and normalized_previous_tab not in tab_set
            and len(normalized_visited_tabs) < 64
        ):
            tab_set.add(normalized_previous_tab)
            normalized_visited_tabs.append(normalized_previous_tab)

        parsed_first = self._parse_iso_utc(first_seen_at)
        parsed_last = self._parse_iso_utc(last_seen_at)
        elapsed_ms: int | None = None
        if parsed_first and parsed_last:
            delta_ms = int((parsed_last - parsed_first).total_seconds() * 1000)
            if 0 <= delta_ms <= 7 * 24 * 60 * 60 * 1000:
                elapsed_ms = delta_ms

        try:
            normalized_transitions = max(0, int(transitions))
        except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
            normalized_transitions = 0

        reached_target = 1 if ("runs" in tab_set or "outputs" in tab_set) else 0

        self.backend.execute(
            """
            INSERT INTO watchlist_ia_experiment_events
            (
                user_id,
                variant,
                session_id,
                previous_tab,
                current_tab,
                transitions,
                visited_tabs_json,
                first_seen_at,
                last_seen_at,
                elapsed_ms,
                reached_target,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.user_id,
                normalized_variant,
                normalized_session[:128],
                normalized_previous_tab,
                normalized_current_tab,
                normalized_transitions,
                json.dumps(normalized_visited_tabs, ensure_ascii=False),
                parsed_first.isoformat() if parsed_first else None,
                parsed_last.isoformat() if parsed_last else None,
                elapsed_ms,
                reached_target,
                now_iso,
            ),
        )
        return True

    def summarize_ia_experiment_events(
        self,
        *,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        since_iso = None
        until_iso = None
        parsed_since = self._parse_iso_utc(since)
        parsed_until = self._parse_iso_utc(until)
        if parsed_since:
            since_iso = parsed_since.isoformat()
        if parsed_until:
            until_iso = parsed_until.isoformat()

        sql = (
            "SELECT variant, session_id, transitions, visited_tabs_json, elapsed_ms, "
            "reached_target, created_at "
            "FROM watchlist_ia_experiment_events WHERE user_id = ?"
        )
        params: list[Any] = [self.user_id]
        if since_iso:
            sql += " AND created_at >= ?"
            params.append(since_iso)
        if until_iso:
            sql += " AND created_at <= ?"
            params.append(until_iso)
        sql += " ORDER BY created_at ASC"
        rows = self.backend.execute(sql, tuple(params)).rows

        events_by_variant: dict[str, int] = {"baseline": 0, "experimental": 0}
        latest_by_session: dict[tuple[str, str], dict[str, Any]] = {}

        for row in rows or []:
            variant = "experimental" if str(row.get("variant") or "").strip().lower() == "experimental" else "baseline"
            events_by_variant[variant] += 1

            session_id = str(row.get("session_id") or "").strip()
            if not session_id:
                continue
            latest_by_session[(variant, session_id)] = row

        session_rows_by_variant: dict[str, list[dict[str, Any]]] = {
            "baseline": [],
            "experimental": [],
        }
        for (variant, _session_id), row in latest_by_session.items():
            session_rows_by_variant[variant].append(row)

        summaries: list[dict[str, Any]] = []
        for variant in ("baseline", "experimental"):
            session_rows = session_rows_by_variant[variant]
            sessions = len(session_rows)
            reached_target_sessions = 0
            transitions_sum = 0.0
            visited_tabs_sum = 0.0
            session_seconds_sum = 0.0
            session_seconds_count = 0

            for row in session_rows:
                try:
                    transitions_sum += float(int(row.get("transitions") or 0))
                except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                    transitions_sum += 0.0

                visited_count = 0
                raw_tabs = row.get("visited_tabs_json")
                if isinstance(raw_tabs, str) and raw_tabs.strip():
                    try:
                        parsed_tabs = json.loads(raw_tabs)
                        if isinstance(parsed_tabs, list):
                            visited_count = len(
                                [tab for tab in parsed_tabs if isinstance(tab, str) and tab.strip()]
                            )
                    except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                        visited_count = 0
                visited_tabs_sum += float(visited_count)

                try:
                    reached_target_sessions += 1 if int(row.get("reached_target") or 0) > 0 else 0
                except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                    reached_target_sessions += 0

                try:
                    elapsed_ms = row.get("elapsed_ms")
                    if elapsed_ms is not None:
                        elapsed_ms_int = int(elapsed_ms)
                        if elapsed_ms_int >= 0:
                            session_seconds_sum += float(elapsed_ms_int) / 1000.0
                            session_seconds_count += 1
                except _WATCHLISTS_DB_NONCRITICAL_EXCEPTIONS:
                    pass

            summaries.append(
                {
                    "variant": variant,
                    "events": int(events_by_variant.get(variant, 0)),
                    "sessions": sessions,
                    "reached_target_sessions": reached_target_sessions,
                    "avg_transitions": (transitions_sum / sessions) if sessions > 0 else 0.0,
                    "avg_visited_tabs": (visited_tabs_sum / sessions) if sessions > 0 else 0.0,
                    "avg_session_seconds": (
                        session_seconds_sum / session_seconds_count
                        if session_seconds_count > 0
                        else 0.0
                    ),
                }
            )

        return summaries

    # ------------------------
    # WebSub subscriptions
    # ------------------------
    @classmethod
    def websub_owners(cls) -> list[int]:
        """Find active subscription owners without initializing any user's content store."""
        shared = get_content_backend(load_comprehensive_config())
        if shared is not None:
            if not shared.table_exists("feed_websub_subscriptions"):
                return []
            rows = shared.execute(_WEBSUB_OWNERS, _WEBSUB_OPEN_STATES).rows
            return sorted(int(row["user_id"]) for row in rows if str(row["user_id"]).isdecimal())

        base = DatabasePaths.resolve_user_db_base_dir()
        owners = []
        for child in base.iterdir():
            if not child.name.isdecimal() or str(int(child.name)) != child.name:
                continue
            try:
                directory = DatabasePaths.resolve_user_base_directory(child.name, base_dir_override=base)
                path = directory / DatabasePaths.MEDIA_DB_NAME
                if not path.is_file():
                    continue
                with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=1)) as conn:
                    present = conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='feed_websub_subscriptions'"
                    ).fetchone()
                    if present and conn.execute(
                        _WEBSUB_OWNERS + " AND s.user_id = ? LIMIT 1",
                        (*_WEBSUB_OPEN_STATES, child.name),
                    ).fetchone():
                        owners.append(int(child.name))
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.bind(error_type=type(exc).__name__).warning("Unable to read an existing WebSub store")
        return sorted(owners)

    @classmethod
    @contextlib.contextmanager
    def existing_websub_owner(cls, user_id: int | str) -> Generator[WatchlistsDatabase | None, None, None]:
        """Open only an existing WebSub table. A shared PostgreSQL pool belongs to its provider."""
        backend = get_content_backend(load_comprehensive_config())
        local = None
        if backend is None:
            path = DatabasePaths.resolve_user_base_directory(user_id) / DatabasePaths.MEDIA_DB_NAME
            if not path.is_file():
                yield None
                return
            local = SQLiteBackend(DatabaseConfig(
                backend_type=BackendType.SQLITE, sqlite_path=path.as_uri() + "?mode=rw", sqlite_wal_mode=False,
            ))
            backend = local
        try:
            yield cls._borrow_backend(str(user_id), backend) if backend.table_exists("feed_websub_subscriptions") else None
        finally:
            if local is not None:
                local.get_pool().close_all()

    def _row_to_websub(self, row: dict[str, Any]) -> WebSubRow:
        return WebSubRow(
            uid=str(row.get("uid") or ""),
            source_uid=str(row.get("source_uid") or ""),
            id=int(row["id"]),
            user_id=str(row["user_id"]),
            source_id=int(row["source_id"]),
            hub_url=str(row["hub_url"]),
            topic_url=str(row["topic_url"]),
            callback_token=str(row["callback_token"]),
            secret=str(row["secret"]),
            state=str(row.get("state") or "pending"),
            lease_seconds=int(row["lease_seconds"]) if row.get("lease_seconds") is not None else None,
            verified_at=row.get("verified_at"),
            expires_at=row.get("expires_at"),
            last_push_at=row.get("last_push_at"),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def create_websub_subscription(
        self,
        *,
        source_id: int,
        hub_url: str,
        topic_url: str,
        callback_token: str,
        secret: str,
        lease_seconds: int | None = None,
        source_uid: str | None = None,
    ) -> WebSubRow:
        # Lock the feed itself: on the first subscription there is no child row to lock.
        with self.transaction() as conn:
            source_query = "SELECT id,uid FROM sources WHERE id = ? AND user_id = ? AND uid=COALESCE(?,uid)"
            if self.backend.backend_type == BackendType.POSTGRESQL:
                source_query += " FOR UPDATE"
            source = self.backend.execute(source_query, (source_id, self.user_id, source_uid), connection=conn).first
            if not source:
                raise KeyError("source_not_found")
            previous = self.backend.execute(
                "SELECT * FROM feed_websub_subscriptions WHERE source_id = ? AND user_id = ? ORDER BY id DESC LIMIT 1",
                (source_id, self.user_id), connection=conn,
            ).first
            if previous and previous["state"] in ("pending", "verified", "subscribe_failed"):
                return self._row_to_websub(previous)
            now = _utcnow_iso()
            res = self._execute_insert(
                "INSERT INTO feed_websub_subscriptions "
                "(user_id,source_id,hub_url,topic_url,callback_token,secret,state,lease_seconds,created_at,updated_at,source_uid) "
                "VALUES (?,?,?,?,?,?,'pending',?,?,?,?)",
                (self.user_id, source_id, hub_url, topic_url, callback_token, secret, lease_seconds, now, now, source["uid"]),
                connection=conn,
            )
            sid = self._extract_lastrowid(res)
            row = self.backend.execute(
                "SELECT * FROM feed_websub_subscriptions WHERE id = ? AND user_id = ?", (sid, self.user_id),
                connection=conn,
            ).first
            if row is None:
                raise RuntimeError("failed_to_create_websub_subscription")
            return self._row_to_websub(row)

    def get_websub_subscription(self, sub_id: int) -> WebSubRow:
        row = self.backend.execute(
            "SELECT * FROM feed_websub_subscriptions WHERE id = ? AND user_id = ?",
            (sub_id, self.user_id),
        ).first
        if not row:
            raise KeyError("websub_subscription_not_found")
        return self._row_to_websub(row)

    def get_websub_subscription_by_token(self, callback_token: str) -> WebSubRow | None:
        row = self.backend.execute(
            _WEBSUB_CALLBACK_ROWS + " AND s.callback_token = ? AND s.user_id = ?",
            (callback_token, self.user_id),
        ).first
        if not row:
            return None
        return self._row_to_websub(row)

    def get_websub_subscription_for_source(self, source_id: int) -> WebSubRow | None:
        row = self.backend.execute(
            "SELECT * FROM feed_websub_subscriptions WHERE source_id = ? AND user_id = ? "
            "ORDER BY id DESC LIMIT 1",
            (source_id, self.user_id),
        ).first
        if not row:
            return None
        return self._row_to_websub(row)

    def update_websub_subscription(self, sub_id: int, patch: dict[str, Any]) -> WebSubRow:
        allowed = {"state", "lease_seconds", "verified_at", "expires_at", "last_push_at"}
        fields: list[str] = []
        params: list[Any] = []
        for key in allowed:
            if key in patch:
                fields.append(f"{key} = ?")
                params.append(patch[key])
        if not fields:
            return self.get_websub_subscription(sub_id)
        # Delivery has its own timestamp. It must not postpone a pending verification retry.
        if patch.keys() & (allowed - {"last_push_at"}):
            fields.append("updated_at = ?")
            params.append(_utcnow_iso())
        params.extend([sub_id, self.user_id])
        self.backend.execute(
            f"UPDATE feed_websub_subscriptions SET {', '.join(fields)} WHERE id = ? AND user_id = ?",  # nosec B608
            tuple(params),
        )
        return self.get_websub_subscription(sub_id)

    def delete_websub_subscription(self, sub_id: int) -> None:
        self.backend.execute(
            "DELETE FROM feed_websub_subscriptions WHERE id = ? AND user_id = ?",
            (sub_id, self.user_id),
        )

    def list_expiring_websub_subscriptions(self, before_iso: str, retry_before: str | None = None) -> list[WebSubRow]:
        rows = self.backend.execute(
            _WEBSUB_CALLBACK_ROWS + " AND s.user_id = ? "
            "AND ((s.state = 'verified' AND (s.expires_at IS NULL OR s.expires_at <= ?)) OR "
            "(s.state IN ('pending','subscribe_failed','unsubscribing','unsubscribe_failed') AND s.updated_at <= ?)) "
            "ORDER BY s.id",
            (self.user_id, before_iso, retry_before),
        ).rows
        return [self._row_to_websub(r) for r in (rows or [])]

    def transition_websub_subscription(
        self, sub: WebSubRow, state: str,
    ) -> WebSubRow | None:
        """Atomically move the observed attempt, returning its new reservation or a lost race."""
        changed = _utcnow_iso()
        with self.transaction() as conn:
            result = self.backend.execute(
                "UPDATE feed_websub_subscriptions SET state = ?, updated_at = ? "
                "WHERE id = ? AND user_id = ? AND callback_token = ? AND state = ? AND updated_at = ?",
                (state, changed, sub.id, self.user_id, sub.callback_token,
                 sub.state, sub.updated_at), connection=conn,
            )
            return replace(sub, state=state, updated_at=changed) if result.rowcount else None

    def request_websub_cancellation(self, source_id: int, retry_before: str) -> tuple[WebSubRow | None, bool]:
        """Persist local refusal before sending an unsubscribe request to the hub."""
        with self.transaction() as conn:
            query = "SELECT id FROM sources WHERE id = ? AND user_id = ?"
            if self.backend.backend_type == BackendType.POSTGRESQL:
                query += " FOR UPDATE"
            self.backend.execute(query, (source_id, self.user_id), connection=conn)
            latest = "SELECT * FROM feed_websub_subscriptions WHERE source_id = ? AND user_id = ? ORDER BY id DESC LIMIT 1"
            if self.backend.backend_type == BackendType.POSTGRESQL:
                latest += " FOR UPDATE"
            row = self.backend.execute(latest, (source_id, self.user_id), connection=conn).first
            if not row:
                return None, False
            sub = self._row_to_websub(row)
            if sub.state == "unsubscribed" or (
                sub.state in ("unsubscribing", "unsubscribe_failed") and sub.updated_at > retry_before
            ):
                return sub, False
            now = _utcnow_iso()
            self.backend.execute(
                "UPDATE feed_websub_subscriptions SET state = 'unsubscribing', updated_at = ? WHERE id = ? AND user_id = ?",
                (now, sub.id, self.user_id), connection=conn,
            )
            return replace(sub, state="unsubscribing", updated_at=now), True

    def confirm_websub_subscription(self, sub: WebSubRow, mode: str, lease_seconds: int) -> bool:
        """Acknowledge the current intent exactly once, including an already confirmed retry."""
        with self.transaction() as conn:
            query = _WEBSUB_CALLBACK_ROWS + " AND s.id = ? AND s.user_id = ? AND s.callback_token = ?"
            if self.backend.backend_type == BackendType.POSTGRESQL:
                query += " FOR UPDATE"
            params = (sub.id, self.user_id, sub.callback_token)
            row = self.backend.execute(query, params, connection=conn).first
            if not row:
                return False
            now = datetime.now(timezone.utc)
            if mode == "subscribe":
                if row["state"] == "verified":
                    return True
                if row["state"] not in ("pending", "subscribe_failed"):
                    return False
                try:
                    expiry = (now + timedelta(seconds=lease_seconds)).isoformat()
                except OverflowError:
                    return False
                self.backend.execute(
                    "UPDATE feed_websub_subscriptions SET state = 'verified', updated_at = ?, verified_at = ?, "
                    "lease_seconds = ?, expires_at = ? WHERE id = ? AND user_id = ? AND callback_token = ?",
                    (now.isoformat(), now.isoformat(), lease_seconds, expiry, *params), connection=conn,
                )
                return True
            if mode == "unsubscribe":
                if row["state"] == "unsubscribed":
                    return True
                if row["state"] in ("unsubscribing", "unsubscribe_failed"):
                    self.backend.execute(
                        "UPDATE feed_websub_subscriptions SET state = 'unsubscribed', updated_at = ? "
                        "WHERE id = ? AND user_id = ? AND callback_token = ?",
                        (now.isoformat(), *params), connection=conn,
                    )
                    return True
            return False
