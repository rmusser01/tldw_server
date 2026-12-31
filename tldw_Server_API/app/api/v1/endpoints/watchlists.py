"""
Watchlists API (sources, groups/tags, jobs, runs)

Implements minimal CRUD and semantics per PRD:
- Tag name→id mapping (accept names, resolve/create internally, return names)
- Bulk sources endpoint at /watchlists/sources/bulk

Scraping and scheduling are stubbed; runs are created on trigger.
"""

from __future__ import annotations

import asyncio
import contextlib
import csv
import difflib
import io
import json
import os
import re
import sqlite3
import tempfile
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from html import escape
from itertools import chain
from pathlib import Path as FilePath
from typing import Any, BinaryIO, Literal, ParamSpec, TypeVar
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from loguru import logger
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, StreamingResponse
from starlette.types import Receive, Scope, Send
from tldw_Server_API.app.api.v1.API_Deps.auth_deps import (
    get_request_user,
    rbac_rate_limit,
    resolve_user_id_for_request,
    User,
)

from tldw_Server_API.app.api.v1.API_Deps.Collections_DB_Deps import get_collections_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.DB_Deps import get_media_db_for_user, try_get_media_db_for_user
from tldw_Server_API.app.api.v1.API_Deps.usage_quota_deps import enforce_llm_quota_on_own_key
from tldw_Server_API.app.api.v1.API_Deps.Watchlists_DB_Deps import get_watchlists_db_for_user
from tldw_Server_API.app.api.v1.endpoints import smart_folders
from tldw_Server_API.app.api.v1.schemas.watchlist_upgrade import GroupDecision, HistoryDecision, UpgradeInventory
from tldw_Server_API.app.core.DB_Management import watchlist_upgrade
from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import (
    FolderSelectionRequest,
    ReadCommand,
    ReadingPreference,
    ReadingPreferenceStatus,
    ReadResult,
    ReadSelectionPreview,
    ReadSelectionRequest,
)
from tldw_Server_API.app.api.v1.utils.pagination import build_offset_pagination_meta
from tldw_Server_API.app.core.AuthNZ.websocket_principal import (
    WS_UNAUTHENTICATED,
    auth_subprotocol,
    resolve_ws_principal_or_deprecated_query,
)
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.Watchlists_DB import (
    JobRow,
    ScrapedItemRow,
    WatchlistJobChangedError,
    WatchlistJobIdentityConflictError,
    WatchlistsDatabase,
)
from tldw_Server_API.app.core.Collections.output_files import OutputFileWriteError, reserved_output_file
from tldw_Server_API.app.core.exceptions import (
    APIValidationError,
    EgressPolicyError,
    InvalidStoragePathError,
    LLMQuotaExceededError,
    NetworkError,
    StorageUnavailableError,
    TemplateValidationError,
    WatchlistSourceConflictError,
)
from tldw_Server_API.app.core.DB_Management.watchlist_reader_state import ReaderConflict
from tldw_Server_API.app.core.Watchlists.reader_state import SelectionIntent
from tldw_Server_API.app.core.Watchlists.reading_sync import ReadingSync
from tldw_Server_API.app.core.Personalization.companion_activity import (
    build_watchlist_source_bulk_import_activity,
    record_companion_activity_events_bulk,
    record_watchlist_item_updated,
    record_watchlist_source_created,
    record_watchlist_source_deleted,
    record_watchlist_source_restored,
    record_watchlist_source_updated,
)
from tldw_Server_API.app.core.Scheduler import SchedulerError
from tldw_Server_API.app.core.Streaming.streams import WebSocketStream
from tldw_Server_API.app.core.testing import is_test_mode as _is_test_mode
from tldw_Server_API.app.core.testing import is_truthy as _is_truthy
from tldw_Server_API.app.core.Watchlists import template_store
from tldw_Server_API.app.core.Watchlists.briefing_contract import (
    BRIEFING_PIPELINE_KEY,
    get_briefing_contract,
    normalize_briefing_output_prefs,
)
from tldw_Server_API.app.core.Watchlists.briefing_delivery import (
    external_delivery_adapters,
    reconcile_successful_delivery_attempt,
)
from tldw_Server_API.app.core.Watchlists.briefing_projection import build_briefing_projection
from tldw_Server_API.app.core.Watchlists.feed_validation import feed_validation_error, feed_validation_errors
from tldw_Server_API.app.core.Watchlists.fetchers import (
    fetch_rss_feed,
)
from tldw_Server_API.app.core.Watchlists.filters import evaluate_filters as _evaluate_filters
from tldw_Server_API.app.core.Watchlists.filters import normalize_filters as _normalize_job_filters
from tldw_Server_API.app.core.Watchlists.opml import iter_opml, parse_opml
from tldw_Server_API.app.core.Watchlists.pipeline import org_requires_include_default
from tldw_Server_API.app.core.Watchlists.report_evidence import (
    build_legacy_live_only_readiness,
    build_report_evidence_snapshot,
)
from tldw_Server_API.app.core.Watchlists.source_preview import (
    SourcePreviewError as _SourcePreviewError,
    apply_fetch_diagnostic_events as _core_apply_fetch_diagnostic_events,
    build_source_preview as _core_build_source_preview,
    build_source_preview_diagnostics as _core_build_source_preview_diagnostics,
    format_fetch_diagnostic_error as _core_format_fetch_diagnostic_error,
    format_selector_diagnostic as _core_format_selector_diagnostic,
    infer_source_dedupe_preview_key as _core_infer_source_dedupe_preview_key,
)
from tldw_Server_API.app.core.Watchlists.source_validation import (
    SourceValidationError as _SourceValidationError,
    create_or_attach_source_non_clobbering as _create_or_attach_source_non_clobbering,
    ensure_forum_enabled as _core_ensure_forum_enabled,
    forum_default_top_n as _core_forum_default_top_n,
    forums_enabled as _core_forums_enabled,
    is_youtube_feed_url as _core_is_youtube_feed_url,
    is_youtube_url as _core_is_youtube_url,
    normalize_and_validate_source_url as _core_normalize_and_validate_source_url,
    normalize_youtube_feed_url as _core_normalize_youtube_feed_url,
)
from tldw_Server_API.app.core.Watchlists.starter_lists import (
    StarterListsUnavailableError as _StarterListsUnavailableError,
    filter_and_annotate_starter_packs as _filter_and_annotate_starter_packs,
    get_starter_pack_by_id as _get_starter_pack_by_id,
    load_starter_lists_catalog as _load_starter_lists_catalog,
    normalize_starter_url as _normalize_starter_url,
)
from tldw_Server_API.app.core.Watchlists.stories import group_stories
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseError as _DatabaseError
from tldw_Server_API.app.core.DB_Management.media_db.errors import DatabaseError as _MediaDatabaseError
from tldw_Server_API.app.services.outputs_service import (
    _build_output_filename,
    _ingest_output_to_media_db,
    _normalize_template_syntax,
    _outputs_dir_for_user,
    _resolve_output_path_for_user,
    _strip_html_for_tts,
    _write_tts_audio_file,
    group_watchlist_items,
    render_output_template,
)

# Lazy/optional notifications import: avoid blocking router load if optional deps fail
try:
    from tldw_Server_API.app.core.Notifications import NotificationsService  # type: ignore
except (ImportError, OSError):

    class NotificationsService:  # type: ignore
        def __init__(self, *, user_id: int, user_email: str | None = None) -> None:
            self.user_id = user_id
            self.user_email = user_email

        async def deliver_email(
            self,
            *,
            subject: str,
            html_body: str,
            text_body: str | None,
            recipients: list[str] | None,
            attachments: list[dict[str, Any]] | None = None,
            fallback_to_user_email: bool = True,
        ) -> Any:
            # Minimal shim for tests; report skipped
            return type(
                "_Result",
                (),
                {"channel": "email", "status": "skipped", "details": {"reason": "notifications_unavailable"}},
            )()

        def deliver_chatbook(
            self,
            *,
            title: str,
            content: str,
            description: str | None = None,
            metadata: dict[str, Any] | None = None,
            document_type: Any = None,
            provider: str = "watchlists",
            model: str = "watchlists",
            conversation_id: int | None = None,
        ) -> Any:
            return type(
                "_Result",
                (),
                {"channel": "chatbook", "status": "skipped", "details": {"reason": "notifications_unavailable"}},
            )()


from tldw_Server_API.app.api.v1.schemas.watchlists_schemas import (  # noqa: E402
    Group,
    GroupCreateRequest,
    GroupsListResponse,
    GroupUpdateRequest,
    Job,
    JobCreateRequest,
    JobDeleteResponse,
    JobsListResponse,
    JobUpdateRequest,
    PreviewItem,
    PreviewResponse,
    Run,
    RunCancelResponse,
    RunDiagnosticsResponse,
    RunDetail,
    RunStageRetryResponse,
    RunsListResponse,
    ScrapedItem,
    ScrapedItemBatchUpdateRequest,
    ScrapedItemBatchUpdateResponse,
    ScrapedItemSortMode,
    ScrapedItemSmartCountsResponse,
    ScrapedItemStoriesResponse,
    ScrapedItemsListResponse,
    ScrapedItemUpdateRequest,
    Source,
    SourceCheckNowItem,
    SourceCreateRequest,
    SourceCreateResponse,
    SourceDeleteResponse,
    SourcePreviewDiagnostics,
    SourcesCheckNowRequest,
    SourcesCheckNowResponse,
    SourcesBulkCreateItem,
    SourcesBulkCreateRequest,
    SourcesBulkCreateResponse,
    SourceSeenResetResponse,
    SourceSeenStats,
    SourcesImportItem,
    SourcesImportResponse,
    SourcesListResponse,
    SourceTestRequest,
    SourceUpdateRequest,
    StarterListApplyRequest,
    StarterListApplyResponse,
    StarterListsResponse,
    Tag,
    TagsListResponse,
    WatchlistDomain,
    WatchlistContentAlert,
    WatchlistContentAlertList,
    WatchlistContentAlertPreview,
    WatchlistContentAlertRule,
    WatchlistContentAlertRuleCreate,
    WatchlistContentAlertRuleList,
    WatchlistContentAlertRuleUpdate,
    WatchlistContentAlertSeverity,
    WatchlistContentAlertStatus,
    WatchlistContentAlertUpdate,
    WatchlistContainer,
    WatchlistCreateRequest,
    WatchlistDeleteResponse,
    WatchlistOutputDeleteResponse,
    WatchlistFiltersPayload,
    WatchlistItemSavedView,
    WatchlistItemSavedViewCreate,
    WatchlistContentAlertMarkAllReadRequest,
    WatchlistContentAlertMarkAllReadResponse,
    WatchlistItemSavedViewsList,
    WatchlistItemSavedViewUpdate,
    WatchlistOutputPreset,
    WatchlistOutputPresetApplyRequest,
    WatchlistOutputPresetApplyResponse,
    WatchlistOutputPresetCreate,
    WatchlistOutputPresetsList,
    WatchlistOutputPresetUpdate,
    WatchlistOnboardingTelemetryIngestRequest,
    WatchlistOnboardingTelemetryIngestResponse,
    WatchlistOnboardingTelemetrySummaryResponse,
    WatchlistIaExperimentTelemetryIngestRequest,
    WatchlistIaExperimentTelemetryIngestResponse,
    WatchlistIaExperimentTelemetrySummaryResponse,
    WatchlistRcTelemetrySummaryResponse,
    WatchlistTelemetryThresholdSummary,
    WatchlistOutput,
    WatchlistOutputCreateRequest,
    WatchlistOutputEvidenceResponse,
    WatchlistOutputsListResponse,
    WatchlistRunAudioResponse,
    WatchlistBriefingProjection,
    WatchlistBriefingRetryRequest,
    WatchlistReportReadiness,
    WatchlistSchedulePreviewRequest,
    WatchlistSchedulePreviewResponse,
    WatchlistsOverviewAlertsSummary,
    WatchlistsOverviewItemsSummary,
    WatchlistsOverviewJobsSummary,
    WatchlistsOverviewOutputsSummary,
    WatchlistsOverviewPausedSource,
    WatchlistsOverviewProblemRun,
    WatchlistsOverviewRunsSummary,
    WatchlistsOverviewSourcesSummary,
    WatchlistsOverviewSummaryResponse,
    WatchlistSummary,
    WatchlistsListResponse,
    WatchlistUpdateRequest,
    WatchlistTemplateCreateRequest,
    WatchlistTemplateDetail,
    WatchlistTemplateListResponse,
    WatchlistTemplateSummary,
    WatchlistTemplateValidationErrorResponse,
    WatchlistTemplateVersionsResponse,
    WatchlistTemplateVersionSummary,
    TemplatePreviewRequest,
    TemplatePreviewResponse,
    TemplateComposerFlowCheckRequest,
    TemplateComposerFlowCheckResponse,
    TemplateComposerFlowIssue,
    TemplateComposerFlowSection,
    TemplateComposerSectionRequest,
    TemplateComposerSectionResponse,
    TemplateValidateRequest,
    TemplateValidationResult,
    TemplateValidationErrorItem,
)
import tldw_Server_API.app.core.Scheduler as _Scheduler
import tldw_Server_API.app.core.Watchlists.briefing_delivery as _briefing_delivery
import tldw_Server_API.app.core.Watchlists.briefing_fulfillment as _briefing_fulfillment
import tldw_Server_API.app.core.Watchlists.fetchers as _fetchers
import tldw_Server_API.app.core.Watchlists.output_enrichment_handler as _output_enrichment_handler
import tldw_Server_API.app.core.Watchlists.output_policy as _output_policy
import tldw_Server_API.app.core.Watchlists.pipeline as _pipeline
import tldw_Server_API.app.core.Watchlists.watchlists_telemetry_metrics as _watchlists_telemetry_metrics
import tldw_Server_API.app.services.outputs_service as _outputs_service

_WATCHLISTS_NONCRITICAL_EXCEPTIONS = (
    AssertionError,
    AttributeError,
    ConnectionError,
    FileNotFoundError,
    IndexError,
    KeyError,
    LookupError,
    OSError,
    PermissionError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    csv.Error,
    json.JSONDecodeError,
    re.error,
    sqlite3.Error,
    HTTPException,
)

router = APIRouter(prefix="/watchlists", tags=["watchlists"])
router.include_router(smart_folders.router)

DEFAULT_OUTPUT_TTL_SECONDS = int(os.getenv("WATCHLIST_OUTPUT_DEFAULT_TTL_SECONDS", "0") or 0)
TEMP_OUTPUT_TTL_SECONDS = int(os.getenv("WATCHLIST_OUTPUT_TEMP_TTL_SECONDS", "86400") or 86400)
DEFAULT_TTS_BRIEF_MAX_ITEMS = int(os.getenv("WATCHLIST_OUTPUT_TTS_BRIEF_MAX_ITEMS", "10") or 10)
REPORT_EXCLUDED_ITEMS_MAX = int(os.getenv("WATCHLIST_REPORT_EXCLUDED_ITEMS_MAX", "200") or 200)
# Max sources pulled into a job scope / listing in one query (TASK-13515): keeps
# source-tag enrichment to a single batched query instead of N per-source queries.
_SOURCE_SCOPE_MAX = max(1, int(os.getenv("WATCHLISTS_SOURCE_SCOPE_MAX", "500") or 500))
TEMPLATE_COMPOSER_FLOW_MAX_DIFF_CHARS = max(
    1024, int(os.getenv("WATCHLIST_TEMPLATE_FLOW_CHECK_MAX_DIFF_CHARS", "50000") or 50000)
)
WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS = max(
    1, int(os.getenv("WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS", "10") or 10)
)

_TEMPLATE_NAME_RE = re.compile(r"^[A-Za-z0-9_\-]+$")
_WATCHLIST_MIN_SCHEDULE_INTERVAL_MINUTES = max(1, int(os.getenv("WATCHLIST_MIN_SCHEDULE_INTERVAL_MINUTES", "5") or 5))
_EMAIL_RECIPIENT_PATTERN = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
_EMAIL_ATTACHMENT_FILENAME_MAX_LENGTH = 255
_EMAIL_ATTACHMENT_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')

_WATCHLISTS_UX_BASELINE = {
    "uc1_f1_first_source_setup_percent": 92.96,
    "uc1_f2_time_to_first_review_seconds": 567.49,
    "uc1_f3_triage_completion_percent": 0.0,
    "uc2_f1_pipeline_completion_percent": 56.72,
    "uc2_f2_text_output_success_percent": 0.06,
    "uc2_f3_audio_output_success_percent": 0.03,
}


def _utcnow_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


@router.post(
    "/schedules/preview",
    response_model=WatchlistSchedulePreviewResponse,
    summary="Preview the next two schedule occurrences",
    dependencies=[Depends(rbac_rate_limit("watchlists.read"))],
)
async def preview_watchlist_schedule(
    payload: WatchlistSchedulePreviewRequest = Body(...),
    current_user: User = Depends(get_request_user),
    _db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> WatchlistSchedulePreviewResponse:
    """Return APScheduler's exact next two occurrences for one authenticated user."""
    _ = current_user
    timezone_name = payload.timezone.strip() or "UTC"
    try:
        schedule_timezone = ZoneInfo(timezone_name)
    except (ValueError, ZoneInfoNotFoundError):
        raise HTTPException(status_code=422, detail="invalid_timezone") from None

    try:
        from apscheduler.triggers.cron import CronTrigger

        trigger = CronTrigger.from_crontab(
            payload.schedule_expr.strip(),
            timezone=schedule_timezone,
        )
    except ValueError:
        raise HTTPException(status_code=422, detail="invalid_schedule_expr") from None

    now = datetime.now(schedule_timezone)
    next_run_at = trigger.get_next_fire_time(None, now)
    following_run_at = (
        trigger.get_next_fire_time(next_run_at, next_run_at)
        if next_run_at is not None
        else None
    )
    third_run_at = (
        trigger.get_next_fire_time(following_run_at, following_run_at)
        if following_run_at is not None
        else None
    )
    next_runs = [dt for dt in (next_run_at, following_run_at, third_run_at) if dt is not None]
    return WatchlistSchedulePreviewResponse(
        next_run_at=next_run_at,
        following_run_at=following_run_at,
        next_runs=next_runs,
    )


def _safe_ratio(numerator: int | float, denominator: int | float) -> float:
    """Return a defensive ratio, defaulting to ``0.0`` for invalid/zero denominators."""
    try:
        num = float(numerator)
        den = float(denominator)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return 0.0
    if den <= 0:
        return 0.0
    return num / den


def _to_percent(value: int | float) -> float:
    """Convert a decimal ratio to percentage points."""
    return float(value) * 100.0


def _percent_delta(current_percent: float, baseline_percent: float) -> float:
    """Return percentage-point delta from baseline."""
    return float(current_percent) - float(baseline_percent)


def _normalize_ia_summary(
    items: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Normalize IA telemetry rows into a baseline/experimental summary payload."""
    baseline: dict[str, Any] = {
        "baseline": {},
        "experimental": {},
        "sessions_total": 0,
        "events_total": 0,
    }
    if not items:
        return baseline
    sessions_total = 0
    events_total = 0
    by_variant: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        variant = "experimental" if str(item.get("variant", "")).strip().lower() == "experimental" else "baseline"
        by_variant[variant] = item
        sessions_total += int(item.get("sessions") or 0)
        events_total += int(item.get("events") or 0)
    baseline["baseline"] = by_variant.get("baseline", {})
    baseline["experimental"] = by_variant.get("experimental", {})
    baseline["sessions_total"] = sessions_total
    baseline["events_total"] = events_total
    return baseline


def _build_thresholds(
    *,
    onboarding_summary: dict[str, Any],
    uc2_backend: dict[str, Any],
) -> list[WatchlistTelemetryThresholdSummary]:
    """Build reporting-only RC threshold evaluations from onboarding and backend telemetry."""
    rates = onboarding_summary.get("rates", {}) if isinstance(onboarding_summary, dict) else {}
    timings = onboarding_summary.get("timings", {}) if isinstance(onboarding_summary, dict) else {}

    setup_completion_percent = _to_percent(float(rates.get("setup_completion_rate") or 0.0))
    setup_delta = _percent_delta(
        setup_completion_percent,
        float(_WATCHLISTS_UX_BASELINE["uc1_f1_first_source_setup_percent"]),
    )
    setup_status: Literal["ok", "potential_breach"] = "potential_breach" if setup_delta <= -10.0 else "ok"

    backend_first_output_percent = _to_percent(float(uc2_backend.get("first_output_success_rate") or 0.0))
    first_output_delta = _percent_delta(
        backend_first_output_percent,
        float(_WATCHLISTS_UX_BASELINE["uc2_f2_text_output_success_percent"]),
    )
    first_output_status: Literal["ok", "potential_breach"] = "potential_breach" if first_output_delta <= -10.0 else "ok"

    onboarding_first_output_median = float(timings.get("median_seconds_to_first_output_success") or 0.0)
    baseline_seconds = float(_WATCHLISTS_UX_BASELINE["uc1_f2_time_to_first_review_seconds"])
    timing_ratio = (
        onboarding_first_output_median / baseline_seconds
        if baseline_seconds > 0 and onboarding_first_output_median > 0
        else 0.0
    )
    timing_status: Literal["ok", "potential_breach"] = "potential_breach" if timing_ratio >= 1.25 else "ok"

    return [
        WatchlistTelemetryThresholdSummary(
            id="setup_completion_drop_10pp",
            label="Setup completion drop >= 10pp vs baseline",
            status=setup_status,
            reporting_only=True,
            metric_value=setup_completion_percent,
            baseline_value=float(_WATCHLISTS_UX_BASELINE["uc1_f1_first_source_setup_percent"]),
            delta=setup_delta,
        ),
        WatchlistTelemetryThresholdSummary(
            id="first_output_success_drop_10pp",
            label="First output success drop >= 10pp vs baseline",
            status=first_output_status,
            reporting_only=True,
            metric_value=backend_first_output_percent,
            baseline_value=float(_WATCHLISTS_UX_BASELINE["uc2_f2_text_output_success_percent"]),
            delta=first_output_delta,
        ),
        WatchlistTelemetryThresholdSummary(
            id="median_first_output_regression_25pct",
            label="Median first-output time regresses >= 25% vs baseline",
            status=timing_status,
            reporting_only=True,
            metric_value=onboarding_first_output_median,
            baseline_value=baseline_seconds,
            delta=(onboarding_first_output_median - baseline_seconds),
        ),
    ]


def _is_expired(expires_at: str | None) -> bool:
    if not expires_at:
        return False
    try:
        return datetime.fromisoformat(expires_at).astimezone(timezone.utc) <= datetime.now(timezone.utc)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return False


def _normalize_filters_payload(raw_json: str | None) -> dict[str, Any] | None:
    if not raw_json:
        return None
    try:
        data = json.loads(raw_json)
        if isinstance(data, dict):
            # Ensure key exists
            if "filters" not in data:
                data["filters"] = []
            return data
        if isinstance(data, list):
            return {"filters": data}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None
    return None


def _normalize_output_prefs(raw_json: str | None) -> dict[str, Any]:
    if not raw_json:
        return {}
    try:
        data = json.loads(raw_json)
        return data if isinstance(data, dict) else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return {}


def _merge_output_prefs(
    base: dict[str, Any] | None,
    ingest_prefs: dict[str, Any] | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base or {})
    if ingest_prefs is not None:
        merged["ingest"] = ingest_prefs
    return merged


# ---- Helpers ----
_EMAIL_TAG_RE = re.compile(r"<[^>]+>")


def _safe_int(value: Any, fallback: int) -> int:
    try:
        if value is None:
            return fallback
        return int(value)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return fallback


def _safe_float(
    value: Any,
    fallback: float | None = None,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    try:
        if value is None:
            return fallback
        parsed = float(value)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return fallback
    if minimum is not None and parsed < minimum:
        return fallback
    if maximum is not None and parsed > maximum:
        return fallback
    return parsed


def _deep_merge_dict(base: dict[str, Any] | None, override: dict[str, Any] | None) -> dict[str, Any]:
    result: dict[str, Any] = dict(base or {})
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge_dict(result[key], value)
        else:
            result[key] = value
    return result


def _get_group_ids(db, source_id: int) -> list[int]:
    """Fetch group IDs for a source, returning [] on failure."""
    try:
        return db.get_source_group_ids(source_id)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return []


def _watchlist_response_from_row(row: Any) -> WatchlistContainer:
    tags: list[str] = []
    try:
        parsed = json.loads(row.tags_json or "[]") if getattr(row, "tags_json", None) else []
        if isinstance(parsed, list):
            tags = [str(tag) for tag in parsed if isinstance(tag, str)]
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        tags = []
    return WatchlistContainer(
        id=int(row.id),
        name=row.name,
        description=getattr(row, "description", None),
        objective=getattr(row, "objective", None),
        domain=getattr(row, "domain", "general"),
        status=getattr(row, "status", "active"),
        priority=getattr(row, "priority", "medium"),
        tags=tags,
        archived_at=getattr(row, "archived_at", None),
        deleted_at=getattr(row, "deleted_at", None),
        restore_expires_at=getattr(row, "restore_expires_at", None),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _json_object_from_text(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None


def _content_alert_rule_response_from_row(row: Any) -> WatchlistContentAlertRule:
    return WatchlistContentAlertRule(
        id=int(row.id),
        watchlist_id=int(row.watchlist_id),
        name=row.name,
        enabled=bool(row.enabled),
        rule_kind=row.rule_kind,
        match_mode=row.match_mode,
        pattern=row.pattern,
        severity=row.severity,
        classification=getattr(row, "classification", None),
        descriptor=getattr(row, "descriptor", None),
        entity_type=getattr(row, "entity_type", None),
        source_constraints=_json_object_from_text(getattr(row, "source_constraints_json", None)),
        metadata=_json_object_from_text(getattr(row, "metadata_json", None)),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _content_alert_response_from_row(row: Any) -> WatchlistContentAlert:
    return WatchlistContentAlert(
        id=int(row.id),
        watchlist_id=int(row.watchlist_id),
        rule_id=int(row.rule_id),
        item_id=int(row.item_id),
        run_id=int(row.run_id),
        job_id=int(row.job_id),
        source_id=int(row.source_id),
        severity=row.severity,
        status=row.status,
        title=getattr(row, "title", None),
        snippet=getattr(row, "snippet", None),
        matched_text=getattr(row, "matched_text", None),
        evidence=_json_object_from_text(getattr(row, "evidence_json", None)) or {},
        dedupe_key=row.dedupe_key,
        created_at=row.created_at,
        read_at=getattr(row, "read_at", None),
        dismissed_at=getattr(row, "dismissed_at", None),
    )


def _get_source_watchlist_ids(db: WatchlistsDatabase, source_id: int) -> list[int]:
    try:
        return db.list_source_watchlist_ids(source_id)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return []


def _ensure_watchlist_exists(db: WatchlistsDatabase, watchlist_id: int | None) -> None:
    if watchlist_id is None:
        return
    try:
        db.get_watchlist(int(watchlist_id))
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None


def _list_watchlist_job_ids(db: WatchlistsDatabase, watchlist_id: int) -> list[int]:
    job_ids: list[int] = []
    page_size = 500
    offset = 0
    while True:
        rows, total = db.list_jobs(q=None, limit=page_size, offset=offset, watchlist_id=watchlist_id)
        if not rows:
            break
        job_ids.extend(int(row.id) for row in rows)
        offset += len(rows)
        if offset >= total:
            break
    return job_ids


def _source_response_from_row(
    db: WatchlistsDatabase, row: Any, *, group_ids: list[int] | None = None
) -> Source:
    settings = None
    try:
        settings = json.loads(row.settings_json) if getattr(row, "settings_json", None) else None
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        settings = None
    return Source(
        id=row.id,
        name=row.name,
        url=row.url,
        source_type=row.source_type,  # type: ignore[assignment]
        active=bool(row.active),
        tags=list(getattr(row, "tags", []) or []),
        group_ids=_get_group_ids(db, row.id) if group_ids is None else group_ids,
        watchlist_ids=_get_source_watchlist_ids(db, row.id),
        settings=settings,
        last_scraped_at=row.last_scraped_at,
        last_success_at=row.last_success_at,
        consec_errors=int(row.consec_errors or 0),
        consec_not_modified=int(row.consec_not_modified or 0),
        defer_until=row.defer_until,
        status=row.status,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _job_response_from_row(row: Any, *, wf_schedule_id: str | None = None) -> Job:
    output_prefs = _normalize_output_prefs(getattr(row, "output_prefs_json", None))
    ingest_prefs = output_prefs.get("ingest") if isinstance(output_prefs, dict) else None
    return Job(
        id=row.id,
        name=row.name,
        description=row.description,
        watchlist_id=getattr(row, "watchlist_id", None),
        scope=(json.loads(row.scope_json or "{}")),
        schedule_expr=row.schedule_expr,
        timezone=row.schedule_timezone,
        active=bool(row.active),
        max_concurrency=row.max_concurrency,
        per_host_delay_ms=row.per_host_delay_ms,
        retry_policy=(json.loads(row.retry_policy_json or "{}")),
        output_prefs=output_prefs,
        ingest_prefs=ingest_prefs,
        job_filters=_normalize_filters_payload(getattr(row, "job_filters_json", None)),
        created_at=row.created_at,
        updated_at=row.updated_at,
        last_run_at=row.last_run_at,
        next_run_at=row.next_run_at,
        wf_schedule_id=wf_schedule_id,
    )


def _register_watchlist_job_schedule(
    db: WatchlistsDatabase,
    row: JobRow,
    current_user: User,
) -> JobRow:
    """Persist the next run time and attach the job's managed schedule."""
    try:
        next_run = _compute_next_run(row.schedule_expr, row.schedule_timezone)
        if next_run:
            db.set_job_history(row.id, next_run_at=next_run)
            row = db.get_job(row.id)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        pass
    if not row.schedule_expr:
        return row
    try:
        from tldw_Server_API.app.services.workflows_scheduler import register_watchlist_schedule

        register_watchlist_schedule(
            db, row,
            tenant_id=str(getattr(current_user, "tenant_id", "default")),
            timezone=_normalize_tz(row.schedule_timezone) or "UTC",
        )
        row = db.get_job(row.id)
    except Exception:
        logger.warning("Watchlists: could not attach schedule for job {}", row.id)
    return row


def _reading_sync(
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
    collections: CollectionsDatabase = Depends(get_collections_db_for_user),
) -> ReadingSync:
    """Use only the authenticated user's two stores."""
    try:
        return ReadingSync(db, collections)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="reader_not_found") from exc


_ReaderParams = ParamSpec("_ReaderParams")
_ReaderResult = TypeVar("_ReaderResult")


async def _reader_request(
    handler: Callable[_ReaderParams, _ReaderResult], /, *args: _ReaderParams.args, **kwargs: _ReaderParams.kwargs
) -> _ReaderResult:
    """Perform blocking reader work off the event loop and request a refresh on conflict."""
    try:
        result: _ReaderResult = await run_in_threadpool(handler, *args, **kwargs)
        return result
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="reader_target_not_found") from exc
    except ReaderConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/reader-upgrade", dependencies=[Depends(rbac_rate_limit("watchlists.read"))])
async def inspect_reader_upgrade(
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> UpgradeInventory:
    """Inspect historical Updates and pending group links before and after cutover."""
    return await _reader_request(watchlist_upgrade.inventory, db, offset, limit)


@router.post("/reader-upgrade", dependencies=[Depends(rbac_rate_limit("watchlists.create"))])
async def reconcile_reader_upgrade(
    decision: GroupDecision | HistoryDecision,
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> UpgradeInventory:
    """Bind or discard one candidate, or acknowledge an inspection-only history."""
    return await _reader_request(watchlist_upgrade.reconcile, db, decision)


@router.get("/reading-sync", dependencies=[Depends(rbac_rate_limit("watchlists.read"))])
async def get_reading_preference(sync: ReadingSync = Depends(_reading_sync)) -> ReadingPreferenceStatus:
    """Get this owner's current cross-product reading preference."""
    return await _reader_request(sync.preference)


@router.put("/reading-sync", dependencies=[Depends(rbac_rate_limit("watchlists.create"))])
async def update_reading_preference(
    payload: ReadingPreference, sync: ReadingSync = Depends(_reading_sync)
) -> ReadingPreferenceStatus:
    """Change subsequent decisions without reconciling historical reads."""
    return await _reader_request(sync.set_preference, payload.mode, payload.version)


@router.post("/read-selections", dependencies=[Depends(rbac_rate_limit("watchlists.read"))])
async def create_read_selection(
    payload: ReadSelectionRequest | FolderSelectionRequest, sync: ReadingSync = Depends(_reading_sync)
) -> ReadSelectionPreview:
    """Show distinct authorized copies before accepting a read action."""
    if isinstance(payload, FolderSelectionRequest):
        await smart_folders.folder_request(smart_folders.require_folders, sync.db)
        return sync.preview(await smart_folders.folder_request(sync.freeze_folder, payload))
    intent = SelectionIntent(action=payload.action, origin=payload.origin)
    return sync.preview(await _reader_request(sync.freeze, intent, payload.ids))


@router.post("/read-actions", dependencies=[Depends(rbac_rate_limit("watchlists.create"))])
async def apply_read_action(payload: ReadCommand, sync: ReadingSync = Depends(_reading_sync)) -> ReadResult:
    """Confirm one frozen reader decision, idempotently."""
    if payload.folder_uid is not None:
        await smart_folders.folder_request(smart_folders.require_folders, sync.db)
    return await _reader_request(sync.apply, payload)


@router.get(
    "",
    response_model=WatchlistsListResponse,
    summary="List Watchlists",
    dependencies=[Depends(rbac_rate_limit("watchlists.read"))],
)
async def list_watchlists(
    status_filter: str | None = Query(None, alias="status"),
    include_deleted: bool = Query(False),
    include_summary: bool = Query(False, description="Add unread and health counts to each Watchlist."),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> WatchlistsListResponse:
    _ = current_user
    try:
        db.ensure_default_watchlist_for_unscoped_content()
        limit = size
        offset = (page - 1) * limit
        rows, total = db.list_watchlists(
            status=status_filter,
            include_deleted=include_deleted,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    items = [_watchlist_response_from_row(row) for row in rows]
    # Keep the catalog navigable during reconciliation, without publishing ambiguous counts.
    if include_summary and not await run_in_threadpool(watchlist_upgrade.blocked, db):
        summaries = await run_in_threadpool(db.get_watchlist_summaries, [item.id for item in items])
        for item in items:
            item.summary = WatchlistSummary(**summaries[item.id])
    return WatchlistsListResponse(
        items=items,
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(rows),
        ),
    )


@router.post(
    "",
    response_model=WatchlistContainer,
    status_code=status.HTTP_201_CREATED,
    summary="Create Watchlist",
    dependencies=[Depends(rbac_rate_limit("watchlists.create"))],
)
async def create_watchlist(
    payload: WatchlistCreateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> WatchlistContainer:
    _ = current_user
    try:
        row = db.create_watchlist(
            name=payload.name,
            description=payload.description,
            objective=payload.objective,
            domain=payload.domain,
            status=payload.status,
            priority=payload.priority,
            tags=payload.tags,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _watchlist_response_from_row(row)


def _watchlists_event_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_truthy_env(raw: str | None) -> bool:
    if raw is None:
        return False
    return _is_truthy(raw.strip())


def _watchlists_runs_require_admin() -> bool:
    explicit = os.getenv("WATCHLISTS_RUNS_REQUIRE_ADMIN")
    if explicit is not None:
        return _is_truthy_env(explicit)
    # Keep parity with existing frontend toggle if backend-specific flag is absent.
    return _is_truthy_env(os.getenv("NEXT_PUBLIC_RUNS_REQUIRE_ADMIN"))


def _normalize_claim_values(raw: Any) -> list[str]:
    values = raw if isinstance(raw, (list, tuple, set)) else ([raw] if raw is not None else [])
    out: list[str] = []
    for value in values:
        text = str(value).strip().lower()
        if text:
            out.append(text)
    return out


def _is_runs_admin_user(current_user: User) -> bool:
    """
    Determine admin authorization from explicit role/permission claims only.

    Legacy profile booleans/columns like ``is_superuser`` and ``role`` are
    intentionally ignored for runs-gated and cross-user watchlists paths, and
    ``is_admin`` booleans are not trusted unless represented as claims.
    """
    try:
        if "admin" in _normalize_claim_values(getattr(current_user, "roles", [])):
            return True
        permission_values = _normalize_claim_values(getattr(current_user, "permissions", []))
        if "admin" in permission_values:
            return True
        if "*" in permission_values:
            return True
        if "system.configure" in permission_values:
            return True
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return False
    return False


def _enforce_runs_admin_if_configured(current_user: User) -> None:
    if not _watchlists_runs_require_admin():
        return
    if _is_runs_admin_user(current_user):
        return
    raise HTTPException(status_code=403, detail="watchlists_runs_admin_required")


def _watchlists_sharing_mode() -> str:
    """Resolve sharing policy for cross-user watchlists access.

    Supported values:
    - private_only: disallow cross-user access
    - admin_same_org: allow admin cross-user access only for users that share an org
    - admin_cross_user (default): allow admin-only cross-user access
    """
    raw = str(os.getenv("WATCHLIST_SHARING_MODE", "admin_cross_user") or "").strip().lower()
    normalized = raw.replace("-", "_")
    if normalized in {"private", "private_only", "none", "disabled"}:
        return "private_only"
    if normalized in {"admin_same_org", "admin_same_tenant", "org_scoped"}:
        return "admin_same_org"
    if normalized in {"admin", "admin_only", "admin_cross_user"}:
        return "admin_cross_user"
    return "admin_cross_user"


async def _resolve_user_org_ids(user_id: int) -> set[int]:
    """Resolve org membership IDs for a user (best-effort)."""
    try:
        from tldw_Server_API.app.core.AuthNZ.orgs_teams import list_org_memberships_for_user

        memberships = await list_org_memberships_for_user(int(user_id))
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return set()

    out: set[int] = set()
    for entry in memberships or []:
        try:
            org_id = int((entry or {}).get("org_id"))
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            continue
        if org_id > 0:
            out.add(org_id)
    return out


async def _resolve_target_watchlists_user_id(current_user: User, target_user_id: int | None) -> int:
    current_user_id = _safe_int(getattr(current_user, "id", None), -1)
    if current_user_id <= 0:
        raise HTTPException(status_code=500, detail="watchlists_invalid_user")
    if target_user_id is None or int(target_user_id) == current_user_id:
        return current_user_id
    sharing_mode = _watchlists_sharing_mode()
    if sharing_mode == "private_only":
        raise HTTPException(status_code=403, detail="watchlists_private_only_mode")
    if not _is_runs_admin_user(current_user):
        raise HTTPException(status_code=403, detail="watchlists_admin_required_for_target_user")
    resolved_target = int(target_user_id)
    if sharing_mode == "admin_same_org":
        actor_org_ids = await _resolve_user_org_ids(current_user_id)
        target_org_ids = await _resolve_user_org_ids(resolved_target)
        if not actor_org_ids or not target_org_ids or actor_org_ids.isdisjoint(target_org_ids):
            raise HTTPException(status_code=403, detail="watchlists_admin_same_org_required")
    return resolved_target


def _resolve_watchlists_db_for_target_user(
    current_user: User,
    current_db: WatchlistsDatabase,
    target_user_id: int,
) -> WatchlistsDatabase:
    current_user_id = _safe_int(getattr(current_user, "id", None), -1)
    if target_user_id == current_user_id:
        return current_db
    try:
        db = WatchlistsDatabase.for_user(target_user_id)
        db.ensure_schema()
        return db
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"watchlists.resolve_target_db failed for user={target_user_id}: {exc}")
        raise HTTPException(status_code=500, detail="watchlists_db_unavailable") from exc


def _resolve_collections_db_for_target_user(
    current_user: User,
    current_db: CollectionsDatabase,
    target_user_id: int,
) -> CollectionsDatabase:
    """Return a Collections DB bound to the already-authorized target user."""
    current_user_id = _safe_int(getattr(current_user, "id", None), -1)
    if target_user_id == current_user_id:
        return current_db
    try:
        return CollectionsDatabase.for_user(user_id=target_user_id)
    except _DatabaseError as exc:
        logger.error(
            "watchlists.resolve_target_collections_db failed for user={}: error_type={}",
            target_user_id,
            type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="collections_db_unavailable") from exc
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(
            "watchlists.resolve_target_collections_db failed for user={}: error_type={}",
            target_user_id,
            type(exc).__name__,
        )
        raise HTTPException(status_code=500, detail="collections_db_unavailable") from exc


async def _resolve_target_watchlists_context(
    *,
    current_user: User,
    current_db: WatchlistsDatabase,
    target_user_id: int | None,
) -> tuple[int, WatchlistsDatabase]:
    resolved_user_id = await _resolve_target_watchlists_user_id(current_user, target_user_id)
    target_db = _resolve_watchlists_db_for_target_user(current_user, current_db, resolved_user_id)
    return resolved_user_id, target_db


def _normalize_workflow_tenant_id(value: Any) -> str | None:
    """Coerce a tenant identifier to a non-empty string when it is safe to use."""
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return str(value)
    return None


def _resolve_request_tenant_id(current_user: User) -> str:
    return _normalize_workflow_tenant_id(getattr(current_user, "tenant_id", None)) or "default"


async def _resolve_watchlist_workflow_tenant_id(*, current_user: User, resolved_user_id: int) -> str:
    """Resolve the tenant scope used by the target user's workflow database."""
    current_user_id = _safe_int(getattr(current_user, "id", None), -1)
    if current_user_id == int(resolved_user_id):
        return _normalize_workflow_tenant_id(getattr(current_user, "tenant_id", None)) or "default"

    try:
        from tldw_Server_API.app.core.AuthNZ.repos.users_repo import AuthnzUsersRepo

        users_repo = await AuthnzUsersRepo.from_pool()
        target_user = await users_repo.get_user_by_id(int(resolved_user_id))
    except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError) as exc:
        logger.debug(f"watchlists.resolve_workflow_tenant failed for user={resolved_user_id}: {exc}")
        return "default"

    if isinstance(target_user, dict):
        return _normalize_workflow_tenant_id(target_user.get("tenant_id")) or "default"
    return "default"


def _build_email_bodies(content: str | None, fmt: str, title: str, preferred: str = "auto") -> tuple[str, str]:
    raw = content or ""
    mode = preferred.lower()
    if mode == "auto":
        mode = "html" if fmt.lower() == "html" else "text"
    if mode == "html":
        html_body = raw or f"<p>{escape(title)}</p>"
        text_body = _EMAIL_TAG_RE.sub(" ", raw) if raw else title
        text_body = re.sub(r"\s+", " ", text_body).strip()
        return html_body, text_body or title
    text_body = raw or title
    html_body = f"<pre>{escape(raw)}</pre>" if raw else f"<p>{escape(title)}</p>"
    return html_body, text_body


def _normalize_tz(tz: str | None) -> str:
    # Accept PRD-style 'UTC+8' and 'UTC-5' and map to IANA Etc/GMT offsets
    if not tz or tz.upper() == "UTC":
        return "UTC"
    t = tz.strip().upper()
    if t.startswith("UTC+") or t.startswith("UTC-"):
        try:
            sign = 1 if t[3] == "+" else -1
            hours = int(t[4:])
            # Etc/GMT sign is inverted: GMT-8 equals UTC+8
            etc_offset = -sign * hours
            return f"Etc/GMT{('+' if etc_offset>0 else '')}{etc_offset}" if etc_offset != 0 else "Etc/GMT"
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            return "UTC"
    return tz


def _compute_next_run(cron: str | None, timezone: str | None) -> str | None:
    if not cron:
        return None
    try:
        from apscheduler.triggers.cron import CronTrigger

        tz = _normalize_tz(timezone) or "UTC"
        trigger = CronTrigger.from_crontab(cron, timezone=tz)
        from datetime import datetime

        now = datetime.now(trigger.timezone)
        nxt = trigger.get_next_fire_time(None, now)
        return nxt.isoformat() if nxt else None
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None


def _raise_watchlists_validation_error(
    *,
    rule: str,
    message_key: str,
    message: str,
    remediation_key: str,
    remediation: str,
    meta: dict[str, Any] | None = None,
) -> None:
    detail: dict[str, Any] = {
        "code": "watchlists_validation_error",
        "rule": rule,
        "message_key": message_key,
        "message": message,
        "remediation_key": remediation_key,
        "remediation": remediation,
    }
    if isinstance(meta, dict) and meta:
        detail["meta"] = meta
    raise HTTPException(status_code=422, detail=detail)


def _scope_has_selection(scope: dict[str, Any] | None) -> bool:
    if not isinstance(scope, dict):
        return False
    for key in ("sources", "groups", "tags"):
        raw = scope.get(key)
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    return True
                if isinstance(item, (int, float)) and int(item) > 0:
                    return True
                if item not in (None, ""):
                    return True
        elif isinstance(raw, str) and raw.strip():
            return True
        elif isinstance(raw, (int, float)) and int(raw) > 0:
            return True
    return False


def _extract_job_email_recipients(output_prefs: dict[str, Any] | None) -> list[str]:
    if not isinstance(output_prefs, dict):
        return []

    recipients: list[str] = []
    email_cfg = get_briefing_contract(output_prefs, scheduled=False)["delivery"]["email"]
    raw = email_cfg.get("recipients")
    if isinstance(raw, list):
        for value in raw:
            if isinstance(value, str) and value.strip():
                recipients.append(value.strip())

    deduped: list[str] = []
    seen: set[str] = set()
    for value in recipients:
        normalized = value.strip()
        if not normalized:
            continue
        lowered = normalized.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        deduped.append(normalized)
    return deduped


def _find_invalid_email_recipients(recipients: list[str]) -> list[str]:
    invalid: list[str] = []
    for value in recipients:
        normalized = value.strip().lower()
        if not normalized:
            continue
        if not _EMAIL_RECIPIENT_PATTERN.match(normalized):
            invalid.append(value.strip())
    return invalid


def _raw_delivery_configs(output_prefs: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(output_prefs, dict):
        return []
    candidates: list[Any] = [output_prefs.get("deliveries")]
    pipeline = output_prefs.get(BRIEFING_PIPELINE_KEY)
    if isinstance(pipeline, dict):
        candidates.append(pipeline.get("delivery"))
    legacy = output_prefs.get("delivery_config")
    if isinstance(legacy, dict):
        candidates.append(legacy)
        legacy_adapter: dict[str, Any] = {}
        if "email_enabled" in legacy or "email_recipients" in legacy:
            legacy_adapter["email"] = {
                "enabled": legacy.get("email_enabled", False),
                "recipients": legacy.get("email_recipients", []),
            }
        if "create_chatbook" in legacy:
            legacy_adapter["chatbook"] = {"enabled": legacy.get("create_chatbook")}
        if legacy_adapter:
            candidates.append(legacy_adapter)
    return [dict(candidate) for candidate in candidates if isinstance(candidate, dict)]


def _validate_raw_delivery_config(output_prefs: dict[str, Any] | None) -> None:
    """Reject malformed adapter intent before canonical normalization can erase it."""
    from tldw_Server_API.app.core.Notifications.service import (
        MAX_EMAIL_RECIPIENTS,
        normalize_email_recipients,
    )

    if isinstance(output_prefs, dict):
        legacy = output_prefs.get("delivery_config")
        if legacy is not None and not isinstance(legacy, dict):
            _raise_watchlists_validation_error(
                rule="invalid_delivery_configuration",
                message_key="watchlists:jobs.form.deliveryInvalid",
                message="Delivery configuration must be an object.",
                remediation_key="watchlists:jobs.form.deliveryRemediation",
                remediation="Provide a valid delivery configuration.",
            )

    for delivery in _raw_delivery_configs(output_prefs):
        email = delivery.get("email")
        if email is not None and not isinstance(email, dict):
            _raise_watchlists_validation_error(
                rule="invalid_email_delivery",
                message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
                message="Email delivery configuration must be an object.",
                remediation_key="watchlists:jobs.form.emailRecipientsRemediation",
                remediation="Provide a valid email delivery configuration.",
            )
        if isinstance(email, dict):
            raw_recipients = email.get("recipients", [])
            if not isinstance(raw_recipients, list):
                _raise_watchlists_validation_error(
                    rule="invalid_email_recipients",
                    message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
                    message="Email recipients must be a list.",
                    remediation_key="watchlists:jobs.form.emailRecipientsRemediation",
                    remediation="Provide a list of valid recipient addresses.",
                )
            if len(raw_recipients) > MAX_EMAIL_RECIPIENTS:
                _raise_watchlists_validation_error(
                    rule="too_many_email_recipients",
                    message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
                    message="Too many email recipients.",
                    remediation_key="watchlists:jobs.form.emailRecipientsRemediation",
                    remediation=f"Use at most {MAX_EMAIL_RECIPIENTS} recipient addresses.",
                    meta={"count": len(raw_recipients), "maximum": MAX_EMAIL_RECIPIENTS},
                )
            normalized, invalid_count = normalize_email_recipients(raw_recipients)
            if invalid_count:
                invalid_values = [
                    value
                    for value in raw_recipients
                    if isinstance(value, str) and value.strip() and value.strip() not in normalized
                ]
                _raise_watchlists_validation_error(
                    rule="invalid_email_recipients",
                    message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
                    message="Fix invalid email recipients before saving.",
                    remediation_key="watchlists:jobs.form.emailRecipientsRemediation",
                    remediation="Remove or correct invalid recipient addresses.",
                    meta={"count": invalid_count, "invalid_recipients": invalid_values[:10]},
                )
            if bool(email.get("enabled")) and not normalized:
                _raise_watchlists_validation_error(
                    rule="email_recipients_required",
                    message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
                    message="Enabled email delivery requires at least one recipient.",
                    remediation_key="watchlists:jobs.form.emailRecipientsRemediation",
                    remediation="Add a valid recipient or disable email delivery.",
                )

        chatbook = delivery.get("chatbook")
        if chatbook is not None and not isinstance(chatbook, dict):
            _raise_watchlists_validation_error(
                rule="invalid_chatbook_delivery",
                message_key="watchlists:jobs.form.deliveryInvalid",
                message="Chatbook delivery configuration must be an object.",
                remediation_key="watchlists:jobs.form.deliveryRemediation",
                remediation="Provide a valid Chatbook delivery configuration.",
            )
        if isinstance(chatbook, dict):
            metadata = chatbook.get("metadata")
            conversation_id = chatbook.get("conversation_id")
            scalar_limits = {
                "title": 255,
                "description": 4000,
                "provider": 128,
                "model": 128,
            }
            scalar_fields_valid = all(
                value is None
                or (
                    isinstance(value, str)
                    and bool(value.strip())
                    and len(value) <= scalar_limits[field]
                )
                for field, value in ((field, chatbook.get(field)) for field in scalar_limits)
            )
            if (
                (metadata is not None and not isinstance(metadata, dict))
                or (
                    conversation_id is not None
                    and (
                        isinstance(conversation_id, bool)
                        or not isinstance(conversation_id, int)
                        or conversation_id < 1
                    )
                )
                or not scalar_fields_valid
            ):
                _raise_watchlists_validation_error(
                    rule="invalid_chatbook_delivery",
                    message_key="watchlists:jobs.form.deliveryInvalid",
                    message="Chatbook delivery configuration is invalid.",
                    remediation_key="watchlists:jobs.form.deliveryRemediation",
                    remediation="Correct the Chatbook title, metadata, or conversation association.",
                )


def _detect_schedule_interval_minutes(schedule_expr: str | None, timezone: str | None) -> float | None:
    expr = str(schedule_expr or "").strip()
    if not expr:
        return None
    try:
        from apscheduler.triggers.cron import CronTrigger

        tz = _normalize_tz(timezone) or "UTC"
        trigger = CronTrigger.from_crontab(expr, timezone=tz)
        now = datetime.now(trigger.timezone)
        first = trigger.get_next_fire_time(None, now)
        if first is None:
            return None
        second = trigger.get_next_fire_time(first, first + timedelta(seconds=1))
        if second is None:
            return None
        delta_minutes = (second - first).total_seconds() / 60.0
        if delta_minutes <= 0:
            return None
        return delta_minutes
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None


def _validate_job_request(
    *,
    scope: dict[str, Any] | None,
    schedule_expr: str | None,
    timezone: str | None,
    output_prefs: dict[str, Any] | None,
    enforce_scope: bool = True,
    enforce_schedule: bool = True,
    enforce_email_recipients: bool = True,
) -> None:
    if enforce_scope and not _scope_has_selection(scope):
        _raise_watchlists_validation_error(
            rule="scope_required",
            message_key="watchlists:jobs.form.scopeRequired",
            message="Please select at least one feed, group, or tag.",
            remediation_key="watchlists:jobs.form.scopeRemediation",
            remediation="Select at least one feed, group, or tag before saving.",
        )

    if enforce_schedule:
        detected_interval = _detect_schedule_interval_minutes(schedule_expr, timezone)
        if detected_interval is not None and detected_interval < _WATCHLIST_MIN_SCHEDULE_INTERVAL_MINUTES:
            _raise_watchlists_validation_error(
                rule="schedule_too_frequent",
                message_key="watchlists:jobs.form.scheduleTooFrequent",
                message=(
                    "Schedule is too frequent. "
                    f"Minimum interval is every {_WATCHLIST_MIN_SCHEDULE_INTERVAL_MINUTES} minutes."
                ),
                remediation_key="watchlists:schedule.tooFrequentRemediation",
                remediation=("Increase schedule interval to meet the minimum cadence."),
                meta={
                    "minimum_minutes": _WATCHLIST_MIN_SCHEDULE_INTERVAL_MINUTES,
                    "detected_interval_minutes": round(detected_interval, 3),
                },
            )

    if enforce_email_recipients:
        recipients = _extract_job_email_recipients(output_prefs)
        invalid = _find_invalid_email_recipients(recipients)
        if invalid:
            _raise_watchlists_validation_error(
                rule="invalid_email_recipients",
                message_key="watchlists:jobs.form.emailRecipientsInvalidSubmit",
                message="Fix invalid email recipients before saving.",
                remediation_key="watchlists:jobs.form.emailRecipientsRemediation",
                remediation="Remove or correct invalid recipient addresses.",
                meta={
                    "count": len(invalid),
                    "invalid_recipients": invalid[:10],
                },
            )


def _row_to_scraped_item(row) -> ScrapedItem:
    tags: list[str] = []
    try:
        tags = row.tags()
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        raw = getattr(row, "tags_json", None)
        if raw:
            try:
                data = json.loads(raw)
                if isinstance(data, list):
                    tags = [str(t) for t in data if isinstance(t, str)]
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                tags = []
    reviewed_flag = bool(getattr(row, "reviewed", 0))
    queued_for_briefing = bool(getattr(row, "queued_for_briefing", 0))
    return ScrapedItem(
        id=row.id,
        uid=getattr(row, "uid", None) or None,
        run_id=row.run_id,
        job_id=row.job_id,
        source_id=row.source_id,
        media_id=getattr(row, "media_id", None),
        media_uuid=getattr(row, "media_uuid", None),
        url=getattr(row, "url", None),
        title=getattr(row, "title", None),
        summary=getattr(row, "summary", None),
        content=getattr(row, "content", None),
        published_at=getattr(row, "published_at", None),
        tags=tags,
        status=row.status,
        is_read=bool(getattr(row, "is_read", False)),
        read_version=getattr(row, "read_version", 0),
        reader_eligible=getattr(row, "reader_eligible", False),
        reader_ready=getattr(row, "reader_ready", False),
        read_origin=getattr(row, "read_origin", None),
        read_result=getattr(row, "read_result", None),
        review_version=getattr(row, "review_writer", 0),
        reviewed=reviewed_flag,
        queued_for_briefing=queued_for_briefing,
        created_at=row.created_at,
        alert_summary=getattr(row, "alert_summary", None),
    )


def _row_to_item_saved_view(row) -> WatchlistItemSavedView:
    filters: dict[str, Any] = {}
    try:
        parsed = json.loads(row.filters_json or "{}")
        if isinstance(parsed, dict):
            filters = parsed
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        filters = {}
    return WatchlistItemSavedView(
        id=int(row.id),
        watchlist_id=int(row.watchlist_id),
        name=row.name,
        filters=filters,
        sort=row.sort,
        is_default=bool(getattr(row, "is_default", 0)),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _row_to_output_preset(row) -> WatchlistOutputPreset:
    output_prefs: dict[str, Any] = {}
    try:
        parsed = json.loads(row.output_prefs_json or "{}")
    except json.JSONDecodeError:
        logger.opt(exception=True).warning(
            "Invalid output_prefs_json for watchlist output preset id={}",
            getattr(row, "id", "unknown"),
        )
        raise
    if not isinstance(parsed, dict):
        logger.warning(
            "Invalid non-object output_prefs_json for watchlist output preset id={}",
            getattr(row, "id", "unknown"),
        )
        raise ValueError("output_preset_prefs_invalid")
    output_prefs = parsed
    return WatchlistOutputPreset(
        id=int(row.id),
        name=row.name,
        description=getattr(row, "description", None),
        output_prefs=output_prefs,
        is_default=bool(getattr(row, "is_default", 0)),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _parse_output_metadata(row) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if hasattr(row, "metadata"):
        try:
            metadata = row.metadata()
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            metadata = {}
    if not metadata:
        raw = getattr(row, "metadata_json", None)
        if raw:
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    metadata = data
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                metadata = {}
    return metadata if isinstance(metadata, dict) else {}


async def _load_output_content(user_id: int, row) -> str | None:
    storage_path = getattr(row, "storage_path", None)
    if not storage_path:
        return None
    if str(getattr(row, "format", "")).lower() == "mp3":
        return None
    try:
        path = _resolve_output_path_for_user(user_id, storage_path)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None
    try:
        return await run_in_threadpool(path.read_text, encoding="utf-8")
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None


def _build_report_snapshot_filename(output_title: str, ts: str) -> str:
    filename = _build_output_filename(output_title, "evidence", ts, "md")
    stem = filename.rsplit(".", 1)[0]
    return f"{stem}.json"


def _build_watchlist_email_attachment_filename(
    title: str | None,
    output_id: int | None,
    ext: str,
) -> str:
    safe_ext = re.sub(r"[^A-Za-z0-9]+", "", str(ext or "md").lower()) or "md"
    fallback = f"watchlist-output-{output_id or 'unknown'}"
    safe_base = _EMAIL_ATTACHMENT_UNSAFE_FILENAME_RE.sub(
        "_",
        str(title or fallback),
    ).strip(" ._")
    if not safe_base:
        safe_base = fallback

    max_base_length = max(1, _EMAIL_ATTACHMENT_FILENAME_MAX_LENGTH - len(safe_ext) - 1)
    safe_base = safe_base[:max_base_length].rstrip(" ._") or fallback[:max_base_length]
    return f"{safe_base}.{safe_ext}"


async def _write_report_snapshot_for_user(user_id: int, filename: str, snapshot: dict[str, Any]) -> None:
    path = _resolve_output_path_for_user(user_id, filename)
    payload = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, indent=2)
    await run_in_threadpool(path.write_text, payload, encoding="utf-8")


async def _load_report_snapshot_for_user(user_id: int, storage_name: str) -> dict[str, Any]:
    path = _resolve_output_path_for_user(user_id, storage_name)
    raw_payload = await run_in_threadpool(path.read_text, encoding="utf-8")
    payload = json.loads(raw_payload)
    if not isinstance(payload, dict):
        raise ValueError("report_snapshot_invalid")
    return payload


def _resolve_report_preset(requested: str | None, watchlist_row: Any | None) -> str:
    normalized = str(requested or "auto").strip().lower()
    if normalized in {"cti_osint", "news_briefing", "general_research"}:
        return normalized
    domain = str(getattr(watchlist_row, "domain", "") or "").strip().lower()
    if domain in {"cti", "cti_osint", "osint", "threat_intel", "threat_intelligence"}:
        return "cti_osint"
    if domain in {"news", "news_briefing", "journalism"}:
        return "news_briefing"
    return "general_research"


def _source_rows_for_report(db: WatchlistsDatabase, items: list[Any]) -> dict[int, Any]:
    source_ids = sorted(
        {int(getattr(item, "source_id")) for item in items if getattr(item, "source_id", None) is not None}
    )
    # One batched fetch (sources + tags) instead of one get_source per ID;
    # missing IDs are simply absent from the map, matching the old KeyError skip.
    try:
        return db.get_sources_by_ids(source_ids)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return {}


def _report_metadata_from_snapshot(
    *,
    snapshot: dict[str, Any],
    snapshot_path: str,
    preset: str,
) -> dict[str, Any]:
    readiness = snapshot["readiness"] if isinstance(snapshot.get("readiness"), dict) else {}
    source_summary = snapshot["source_summary"] if isinstance(snapshot.get("source_summary"), dict) else {}
    warnings = readiness["warnings"] if isinstance(readiness.get("warnings"), list) else []
    weak_warning_count = sum(
        1 for warning in warnings if isinstance(warning, dict) and str(warning.get("severity") or "warning") != "info"
    )
    return {
        "report_preset": preset,
        "report_schema_version": int(snapshot.get("schema_version") or 1),
        "report_snapshot_path": snapshot_path,
        "report_readiness": readiness,
        "included_item_count": int(snapshot.get("included_count") or 0),
        "excluded_item_count": int(snapshot.get("excluded_count") or 0),
        "excluded_item_total_count": int(snapshot.get("excluded_total_count") or snapshot.get("excluded_count") or 0),
        "excluded_items_truncated": bool(snapshot.get("excluded_items_truncated", False)),
        "source_count": int(source_summary.get("unique_source_count") or 0),
        "alert_count": int(snapshot.get("alert_count") or 0),
        "critical_alert_count": int(snapshot.get("critical_alert_count") or 0),
        "weak_evidence_warning_count": weak_warning_count,
    }


async def _row_to_output(row, *, user_id: int | None = None, content_override: str | None = None) -> WatchlistOutput:
    metadata = _parse_output_metadata(row)
    version = metadata.get("version")
    try:
        version = int(version) if version is not None else 1
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        version = 1
    expires_at = metadata.get("expires_at") if isinstance(metadata, dict) else None
    content = content_override
    if content is None and user_id is not None:
        content = await _load_output_content(user_id, row)
    return WatchlistOutput(
        id=row.id,
        run_id=int(row.run_id or 0),
        job_id=int(row.job_id or 0),
        type=row.type,
        format=row.format,
        title=getattr(row, "title", None),
        content=content,
        storage_path=getattr(row, "storage_path", None),
        metadata=metadata,
        media_item_id=getattr(row, "media_item_id", None),
        chatbook_path=getattr(row, "chatbook_path", None),
        version=version,
        expires_at=expires_at,
        expired=_is_expired(expires_at),
        created_at=row.created_at,
    )


def _items_to_markdown_lines(items: list[ScrapedItem]) -> list[str]:
    lines: list[str] = []
    for idx, itm in enumerate(items, 1):
        entry_title = itm.title or f"Item {idx}"
        line = f"{idx}. [{entry_title}]({itm.url})" if itm.url else f"{idx}. {entry_title}"
        if itm.summary:
            line += f" - {itm.summary}"
        lines.append(line)
    return lines


def _items_to_html_entries(items: list[ScrapedItem]) -> list[str]:
    entries: list[str] = []
    for idx, itm in enumerate(items, 1):
        title_text = escape(itm.title or f"Item {idx}")
        summary_text = escape(itm.summary or "")
        url = itm.url
        entry = f'<li><a href="{escape(url)}">{title_text}</a>' if url else f"<li>{title_text}"
        if summary_text:
            entry += f" - {summary_text}"
        entry += "</li>"
        entries.append(entry)
    return entries


def _render_default_markdown(title: str, items: list[ScrapedItem]) -> str:
    lines = [f"# {title}", ""]
    lines.extend(_items_to_markdown_lines(items))
    return "\n".join(lines)


def _render_default_html(title: str, items: list[ScrapedItem]) -> str:
    body_parts = [f"<h1>{escape(title)}</h1>", "<ol>"]
    body_parts.extend(_items_to_html_entries(items))
    body_parts.append("</ol>")
    return "\n".join(body_parts)


def _job_payload(job_row: Any) -> dict[str, Any]:
    scope = {}
    try:
        scope = json.loads(job_row.scope_json or "{}") if getattr(job_row, "scope_json", None) else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        scope = {}
    retry_policy = {}
    try:
        retry_policy = (
            json.loads(job_row.retry_policy_json or "{}") if getattr(job_row, "retry_policy_json", None) else {}
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        retry_policy = {}
    output_prefs = {}
    try:
        output_prefs = (
            json.loads(job_row.output_prefs_json or "{}") if getattr(job_row, "output_prefs_json", None) else {}
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        output_prefs = {}
    job_filters = None
    try:
        jf = getattr(job_row, "job_filters_json", None)
        if jf:
            parsed = json.loads(jf)
            # Normalize to {"filters": [...]} shape
            if isinstance(parsed, dict):
                job_filters = {"filters": list(parsed.get("filters") or [])}
            elif isinstance(parsed, list):
                job_filters = {"filters": parsed}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        job_filters = None
    return {
        "id": job_row.id,
        "name": job_row.name,
        "description": getattr(job_row, "description", None),
        "watchlist_id": getattr(job_row, "watchlist_id", None),
        "scope": scope,
        "schedule_expr": getattr(job_row, "schedule_expr", None),
        "schedule_timezone": getattr(job_row, "schedule_timezone", None),
        "active": bool(getattr(job_row, "active", True)),
        "max_concurrency": getattr(job_row, "max_concurrency", None),
        "per_host_delay_ms": getattr(job_row, "per_host_delay_ms", None),
        "retry_policy": retry_policy,
        "output_prefs": output_prefs,
        "job_filters": job_filters,
    }


def _run_payload(run_row: Any) -> dict[str, Any]:
    stats = {}
    try:
        stats = json.loads(run_row.stats_json or "{}") if getattr(run_row, "stats_json", None) else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        stats = {}
    return {
        "id": run_row.id,
        "job_id": run_row.job_id,
        "status": run_row.status,
        "started_at": getattr(run_row, "started_at", None),
        "finished_at": getattr(run_row, "finished_at", None),
        "stats": stats,
        "error_msg": getattr(run_row, "error_msg", None),
    }


def _build_output_context(
    title: str,
    job_row: Any,
    run_row: Any,
    items: list[ScrapedItem],
    *,
    groups: list[dict[str, Any]] | None = None,
    briefing_summary: str | None = None,
) -> dict[str, Any]:
    markdown_lines = _items_to_markdown_lines(items)
    html_entries = _items_to_html_entries(items)
    items_payload: list[dict[str, Any]] = []
    for idx, itm in enumerate(items, 1):
        if hasattr(itm, "model_dump"):
            payload = itm.model_dump()
        else:
            payload = {
                "id": itm.id,
                "run_id": itm.run_id,
                "job_id": itm.job_id,
                "source_id": itm.source_id,
                "media_id": itm.media_id,
                "media_uuid": itm.media_uuid,
                "url": itm.url,
                "title": itm.title,
                "summary": itm.summary,
                "published_at": itm.published_at,
                "tags": itm.tags,
                "status": itm.status,
                "reviewed": itm.reviewed,
                "created_at": itm.created_at,
            }
        payload.setdefault("index", idx)
        payload.setdefault("markdown_line", markdown_lines[idx - 1])
        payload.setdefault("html_entry", html_entries[idx - 1])
        items_payload.append(payload)

    effective_groups = groups or []
    effective_summary = briefing_summary or ""
    context = {
        "title": title,
        "generated_at": _utcnow_iso(),
        "job": _job_payload(job_row),
        "run": _run_payload(run_row),
        "items": items_payload,
        "items_markdown": markdown_lines,
        "items_html": html_entries,
        "item_count": len(items_payload),
        "groups": effective_groups,
        "group_count": len(effective_groups),
        "has_groups": len(effective_groups) > 0,
        "briefing_summary": effective_summary,
        "has_briefing_summary": bool(effective_summary),
    }
    return context


def _render_template_with_context(template_str: str, context: dict[str, Any]) -> str:
    return render_output_template(template_str, context)


# --------------------
# Sources
# --------------------
def _is_youtube_url(url: str) -> bool:
    return _core_is_youtube_url(url)


def _is_youtube_feed_url(url: str) -> bool:
    """Accept only canonical YouTube RSS feed URLs.

    Allowed forms:
      - https://www.youtube.com/feeds/videos.xml?channel_id=...
      - https://www.youtube.com/feeds/videos.xml?playlist_id=...
      - https://www.youtube.com/feeds/videos.xml?user=...
    """
    return _core_is_youtube_feed_url(url)


def _normalize_youtube_feed_url(url: str) -> str | None:
    """Attempt to normalize some YouTube URLs to canonical feed URLs.

    Supports channel, playlist, and user URL forms. Other forms are not normalized.
    """
    return _core_normalize_youtube_feed_url(url)


def _normalize_source_url(url: str, source_type: str, response: Response | None = None) -> str:
    """Validate and normalize saved URLs with the same rules as source preview."""
    try:
        normalized, changed = _core_normalize_and_validate_source_url(url, source_type)
    except _SourceValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if changed and response is not None:
        response.headers["X-YouTube-Normalized"] = "1"
        response.headers["X-YouTube-Canonical-URL"] = normalized
    return normalized


def _forums_enabled() -> bool:
    return _core_forums_enabled()


def _forum_default_top_n() -> int:
    """Default number of forum links to probe when no explicit top_n is set."""
    return _core_forum_default_top_n()


def _raise_if_forum_disabled(source_type: str) -> None:
    try:
        _core_ensure_forum_enabled(source_type)
    except _SourceValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _validate_group_ids(db: WatchlistsDatabase, group_ids: list[int] | None) -> list[int]:
    if not group_ids:
        return []
    clean: list[int] = []
    missing: list[int] = []
    for gid in group_ids:
        try:
            gid_int = int(gid)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"watchlists.group_ids: invalid group id {gid}: {exc}")
            raise HTTPException(status_code=400, detail="group_validation_failed") from exc
        try:
            db.get_group(gid_int)
        except KeyError:
            missing.append(gid_int)
        else:
            clean.append(gid_int)
    if missing:
        raise HTTPException(status_code=400, detail=f"group_not_found: {missing}")
    return clean


def _resolve_watchlist_log_path(*, user_id: int, log_path: str | None) -> FilePath | None:
    if not log_path:
        return None
    try:
        base_dir = DatabasePaths.get_user_base_directory(user_id)
        try:
            base_resolved = base_dir.resolve(strict=False)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            base_resolved = base_dir
        candidate = FilePath(log_path)
        if not candidate.is_absolute():
            candidate = base_resolved / candidate
        try:
            candidate_resolved = candidate.resolve(strict=False)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            candidate_resolved = candidate
        try:
            candidate_resolved.relative_to(base_resolved)
        except ValueError:
            logger.warning("watchlists: log path outside user base dir: {}", candidate_resolved)
            return None
        return candidate_resolved
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.debug("watchlists: log path resolve failed: {}", exc)
        return None


def _read_log_chunk(
    *,
    log_path: str | None,
    user_id: int,
    offset: int,
    max_bytes: int,
    inode: int | None,
) -> tuple[str | None, int, int | None]:
    if not log_path:
        return None, offset, inode
    try:
        path = _resolve_watchlist_log_path(user_id=user_id, log_path=log_path)
        if path is None:
            return None, offset, inode
        if not path.exists():
            return None, offset, inode
        stat = path.stat()
        current_inode = getattr(stat, "st_ino", None)
        if inode is not None and current_inode is not None and inode != current_inode:
            offset = 0
        if stat.st_size < offset:
            offset = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(offset)
            chunk = fh.read(max_bytes)
            offset = fh.tell()
        if not chunk:
            return None, offset, current_inode
        return chunk, offset, current_inode
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None, offset, inode


def _read_log_tail(
    *,
    log_path: str | None,
    user_id: int,
    max_bytes: int,
) -> tuple[str | None, int, int | None, bool]:
    if not log_path:
        return None, 0, None, False
    try:
        path = _resolve_watchlist_log_path(user_id=user_id, log_path=log_path)
        if path is None:
            return None, 0, None, False
        if not path.exists():
            return None, 0, None, False
        stat = path.stat()
        inode = getattr(stat, "st_ino", None)
        start = 0
        truncated = False
        if stat.st_size > max_bytes:
            start = max(0, stat.st_size - max_bytes)
            truncated = True
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(start)
            text = fh.read(max_bytes)
            offset = fh.tell()
        if not text:
            return None, offset, inode, truncated
        return text, offset, inode, truncated
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return None, 0, None, False


_OVERVIEW_DELIVERY_ATTENTION_STATUSES = frozenset(
    {"failed", "error", "partial", "partially delivered", "warning"}
)
_OVERVIEW_AUDIO_ATTENTION_STATUSES = frozenset(
    {"enqueue_failed", "failed", "error", "configuration_required", "queue_unavailable"}
)


def _normalize_overview_status_text(value: Any) -> str:
    text = re.sub(r"[_-]+", " ", str(value or "").strip().lower())
    return re.sub(r"\s+", " ", text)


def _output_has_delivery_issue(metadata: dict[str, Any]) -> bool:
    if _normalize_overview_status_text(metadata.get("delivery_status")) in _OVERVIEW_DELIVERY_ATTENTION_STATUSES:
        return True
    deliveries = metadata.get("deliveries")
    if isinstance(deliveries, list):
        for entry in deliveries:
            if isinstance(entry, dict):
                if _normalize_overview_status_text(entry.get("status")) in _OVERVIEW_DELIVERY_ATTENTION_STATUSES:
                    return True
            elif isinstance(entry, str):
                if _normalize_overview_status_text(entry) in _OVERVIEW_DELIVERY_ATTENTION_STATUSES:
                    return True
        return False
    if isinstance(deliveries, dict):
        for entry in deliveries.values():
            if isinstance(entry, str):
                if _normalize_overview_status_text(entry) in _OVERVIEW_DELIVERY_ATTENTION_STATUSES:
                    return True
            elif isinstance(entry, dict):
                if _normalize_overview_status_text(entry.get("status")) in _OVERVIEW_DELIVERY_ATTENTION_STATUSES:
                    return True
        return False
    return False


def _output_has_audio_issue(metadata: dict[str, Any]) -> bool:
    audio = metadata["audio"] if isinstance(metadata.get("audio"), dict) else {}
    requested = bool(
        metadata.get("audio_briefing_requested") is True
        or metadata.get("generate_audio") is True
        or audio.get("requested") is True
        or audio.get("enabled") is True
    )
    status_val = (
        metadata.get("audio_briefing_status")
        or metadata.get("audio_status")
        or audio.get("status")
    )
    status_key = _normalize_overview_status_text(status_val).replace(" ", "_")
    if status_key in _OVERVIEW_AUDIO_ATTENTION_STATUSES:
        return True
    return requested and status_key == "skipped"


def _summarize_watchlist_outputs(
    watchlists_db: WatchlistsDatabase,
    collections_db: CollectionsDatabase,
    *,
    watchlist_id: int | None,
) -> WatchlistsOverviewOutputsSummary:
    scoped_job_ids: list[int] | None = None
    if watchlist_id is not None:
        scoped_job_ids = _list_watchlist_job_ids(watchlists_db, watchlist_id)
        if not scoped_job_ids:
            return WatchlistsOverviewOutputsSummary()

    # Bound inspection to the 100 most recent outputs (O(1) per overview load, matching prior client window)
    # while returning the authoritative total count from collections_db.
    rows, reported_total = collections_db.list_output_artifacts(
        job_ids=scoped_job_ids,
        limit=100,
        offset=0,
        metadata_origin="watchlists",
    )
    expired = 0
    delivery_issues = 0
    audio_issues = 0
    attention = 0
    matching_recent = 0
    for row in rows:
        metadata = _parse_output_metadata(row)
        if metadata.get("origin") != "watchlists":
            continue
        matching_recent += 1
        has_expired = _is_expired(metadata.get("expires_at"))
        has_delivery_issue = _output_has_delivery_issue(metadata)
        has_audio_issue = _output_has_audio_issue(metadata)
        if has_expired:
            expired += 1
        if has_delivery_issue:
            delivery_issues += 1
        if has_audio_issue:
            audio_issues += 1
        if has_expired or has_delivery_issue or has_audio_issue:
            attention += 1

    total = int(reported_total) if reported_total is not None else matching_recent
    return WatchlistsOverviewOutputsSummary(
        total=max(total, matching_recent),
        expired=expired,
        delivery_issues=delivery_issues,
        audio_issues=audio_issues,
        attention=attention,
    )


@router.get(
    "/overview",
    response_model=WatchlistsOverviewSummaryResponse,
    summary="Get aggregated Watchlists overview summary",
)
async def get_watchlists_overview(
    watchlist_id: int | None = Query(None, ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: inspect overview summary for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
):
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    target_collections_db = _resolve_collections_db_for_target_user(
        current_user,
        collections_db,
        resolved_user_id,
    )
    await run_in_threadpool(_ensure_watchlist_exists, target_db, watchlist_id)
    await _reader_request(watchlist_upgrade.require_reviewed, target_db)
    summary = await run_in_threadpool(target_db.get_overview_summary, watchlist_id=watchlist_id)
    outputs_summary = _summarize_watchlist_outputs(
        target_db,
        target_collections_db,
        watchlist_id=watchlist_id,
    )
    runs_data = summary["runs"]
    return WatchlistsOverviewSummaryResponse(
        watchlist_id=summary["watchlist_id"],
        sources=WatchlistsOverviewSourcesSummary(**summary["sources"]),
        paused_sources=[
            WatchlistsOverviewPausedSource(**entry)
            for entry in (summary.get("paused_sources") or [])
        ],
        jobs=WatchlistsOverviewJobsSummary(**summary["jobs"]),
        runs=WatchlistsOverviewRunsSummary(
            total=runs_data["total"],
            running=runs_data["running"],
            pending=runs_data["pending"],
            succeeded=runs_data.get("succeeded", 0),
            failed=runs_data["failed"],
            partial=runs_data["partial"],
            recent_failed=runs_data.get("recent_failed", 0),
            recent_partial=runs_data.get("recent_partial", 0),
            recent_source_error_runs=runs_data.get("recent_source_error_runs", 0),
            source_error_runs=runs_data["source_error_runs"],
            recent_problem_runs=[
                WatchlistsOverviewProblemRun(**entry)
                for entry in runs_data["recent_problem_runs"]
            ],
        ),
        outputs=outputs_summary,
        alerts=WatchlistsOverviewAlertsSummary(**summary["alerts"]),
        items=WatchlistsOverviewItemsSummary(**summary["items"]),
    )


@router.post("/sources", response_model=SourceCreateResponse, summary="Create a source")
async def create_source(
    payload: SourceCreateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    response: Response = None,  # type: ignore[assignment]
):
    try:
        _raise_if_forum_disabled(str(payload.source_type))
        group_ids: list[int] | None = payload.group_ids
        if group_ids is not None:
            group_ids = _validate_group_ids(db, group_ids)
        _ensure_watchlist_exists(db, payload.watchlist_id)
        url_str = _normalize_source_url(str(payload.url), payload.source_type, response)
        if payload.source_type == "rss":
            if reason := await feed_validation_error(url_str, getattr(current_user, "tenant_id", None) or "default"):
                raise APIValidationError(reason)
        row = db.create_source(
            name=payload.name,
            url=url_str,
            source_type=str(payload.source_type),
            active=payload.active,
            settings_json=(json.dumps(payload.settings) if payload.settings else None),
            tags=payload.tags or [],
            group_ids=group_ids or [],
            watchlist_id=payload.watchlist_id,
        )
        # Ensure tags reflect payload even when source pre-exists (idempotent create)
        if payload.tags is not None:
            try:
                tags = db.set_source_tags(row.id, payload.tags)
                row.tags = tags  # type: ignore[attr-defined]
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                pass
        if payload.group_ids is not None:
            with contextlib.suppress(_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
                db.set_source_groups(row.id, group_ids or [])
    except HTTPException:
        # Propagate validation/HTTP errors unchanged
        raise
    except WatchlistSourceConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"create_source failed: {e}")
        raise HTTPException(status_code=400, detail="source_create_failed") from e
    source = _source_response_from_row(db, row)
    record_watchlist_source_created(user_id=current_user.id, source=source)
    return SourceCreateResponse(**source.model_dump(), was_created=row.was_created, was_attached=row.was_attached)


@router.delete(
    "/{watchlist_id}/sources/{source_id}",
    status_code=204,
    response_class=Response,
    summary="Detach a source from a watchlist",
)
async def detach_watchlist_source(
    watchlist_id: int = Path(..., ge=1),
    source_id: int = Path(..., ge=1),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> Response:
    """Remove one membership while preserving the source and its other memberships."""
    try:
        db.detach_source_from_watchlist(watchlist_id, source_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from None
    return Response(status_code=204)


@router.get("/sources", response_model=SourcesListResponse, summary="List sources")
async def list_sources(
    q: str | None = Query(None),
    tags: list[str] | None = Query(None, description="Filter by tag names (AND semantics)"),
    groups: list[int] | None = Query(None, description="Filter by group IDs (OR semantics)"),
    source_type: str | None = Query(None, description="Filter by source type (e.g. rss, site, forum)"),
    type_: str | None = Query(None, alias="type", description="Alias for source_type"),
    health_status: Literal["healthy", "paused", "error", "inactive"] | None = Query(
        None,
        description="Filter sources by server-side health bucket",
    ),
    watchlist_id: int | None = Query(None, ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: list sources for another user ID.",
    ),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    limit = size
    offset = (page - 1) * limit
    _ensure_watchlist_exists(target_db, watchlist_id)
    effective_source_type = (source_type or type_ or "").strip() or None
    rows, total = target_db.list_sources(
        q=q,
        tag_names=tags,
        limit=limit,
        offset=offset,
        group_ids=groups,
        watchlist_id=watchlist_id,
        source_type=effective_source_type,
        health_status=health_status,
    )
    paused_count = target_db.count_paused_sources(
        q=q,
        tag_names=tags,
        group_ids=groups,
        watchlist_id=watchlist_id,
        source_type=effective_source_type,
    )
    # Batch-fetch group IDs to avoid N+1
    source_ids = [int(r.id) for r in rows]
    try:
        groups_map = target_db.get_source_group_ids_batch(source_ids) if source_ids else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        groups_map = {}
    items = [
        _source_response_from_row(target_db, r, group_ids=groups_map.get(int(r.id), [])) for r in rows
    ]
    return SourcesListResponse(
        items=items,
        total=total,
        paused_count=paused_count,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
        ),
    )


# OPML import/export placed before /sources/{source_id} to avoid route conflicts
class _OPMLResponse(StreamingResponse):
    """Stream the completed snapshot and close its spool even if sending is interrupted."""

    def __init__(self, document: BinaryIO):
        self.document = document
        length = document.tell()
        document.seek(0)
        super().__init__(
            iter(lambda: document.read(64 * 1024), b""),
            media_type="application/xml", headers={"Content-Length": str(length)},
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.document.close()


@router.get(
    "/sources/export",
    response_class=Response,
    responses={
        200: {
            "description": "Watchlist sources exported as OPML XML.",
            "content": {
                "application/xml": {},
            },
        },
    },
    summary="Export sources to OPML",
)
async def export_sources_opml(
    tag: list[str] | None = Query(None, description="Filter by tag(s)"),
    group: list[int] | None = Query(None, description="Filter by group id(s) (OR semantics)"),
    type: str | None = Query(None, description="Filter by source_type (rss/site/forum)"),
    watchlist_id: int | None = Query(None, ge=1, description="Filter exported feeds to a specific watchlist"),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: export sources for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    def build_document() -> _OPMLResponse:
        # Finish the database read before sending headers or waiting on a slow client.
        document = tempfile.SpooledTemporaryFile(max_size=256 * 1024, mode="w+b")
        try:
            with contextlib.closing(target_db.iter_opml_sources(tag, group, watchlist_id=watchlist_id)) as feeds:
                selected = feeds if not type or type.lower() == "rss" else ()
                for part in iter_opml(selected):
                    document.write(part.encode("utf-8"))
            return _OPMLResponse(document)
        except BaseException:
            document.close()
            raise

    return await run_in_threadpool(build_document)


@router.post("/sources/import", response_model=SourcesImportResponse, summary="Import sources from OPML")
async def import_sources_opml(
    request: Request,
    file: UploadFile = File(...),
    active: bool = Form(True),
    tags: list[str] | None = Form(None),
    group_id: int | None = Form(None),
    watchlist_id: int | None = Form(None),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    response: Response = None,  # type: ignore[assignment]
):
    content = await file.read()
    entries = parse_opml(content)
    if group_id is not None:
        _validate_group_ids(db, [group_id])
    _ensure_watchlist_exists(db, watchlist_id)
    items: list[SourcesImportItem] = []
    companion_events: list[dict[str, Any]] = []
    created = skipped = errors = 0
    default_tags = tags or []
    normalized_urls: dict[str, str] = {}
    for entry in entries:
        try:
            normalized_urls[entry.url] = _normalize_source_url(entry.url, "rss")
        except HTTPException:
            continue  # Report an unsupported YouTube URL in its original position below.
    existing_by_url = {}
    urls_to_check: dict[str, None] = {}
    feed_errors = {}
    for url in dict.fromkeys(normalized_urls.values()):
        try:
            existing = db.get_source_by_url(url)
        except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError):
            # The idempotent insert below can still resolve a duplicate.
            existing = None
        existing_by_url[url] = existing
        if existing is not None and existing.source_type != "rss":
            feed_errors[url] = str(WatchlistSourceConflictError())
        elif existing is None or (
            watchlist_id is not None and watchlist_id not in _get_source_watchlist_ids(db, existing.id)
        ):
            urls_to_check[url] = None
    feed_errors.update(
        await feed_validation_errors(urls_to_check, getattr(current_user, "tenant_id", None) or "default")
    )
    for e in entries:
        url_str = normalized_urls.get(e.url, "")
        error = feed_errors.get(url_str)
        if not url_str:
            error = "invalid_youtube_rss_url" if e.url else "missing_url"
        if error:
            items.append(SourcesImportItem(url=e.url, name=e.name, status="error", error=error))
            errors += 1
            continue
        try:
            existing = existing_by_url[url_str]
            if existing is not None:
                if watchlist_id is not None and url_str in urls_to_check:
                    db.add_source_to_watchlist(watchlist_id, existing.id, expected_source=existing)
                items.append(
                    SourcesImportItem(
                        url=url_str, name=existing.name, id=existing.id, status="skipped", error="duplicate_source"
                    )
                )
                skipped += 1
                continue
            row = db.create_source(
                name=e.name or e.url,
                url=url_str,
                source_type="rss",
                active=bool(active),
                settings_json=None,
                tags=default_tags,
                group_ids=([group_id] if group_id else []),
                watchlist_id=watchlist_id,
            )
            existing_by_url[url_str] = row
            if not row.was_created:
                items.append(
                    SourcesImportItem(url=url_str, name=row.name, id=row.id, status="skipped", error="duplicate_source")
                )
                skipped += 1
                continue
            companion_events.append(
                build_watchlist_source_bulk_import_activity(
                    source=row,
                    operation="import_create",
                    route="/api/v1/watchlists/sources/import",
                    surface="api.watchlists.sources.import",
                )
            )
            items.append(SourcesImportItem(url=url_str, name=e.name or row.name, id=row.id, status="created"))
            created += 1
        except WatchlistSourceConflictError as exc:
            items.append(SourcesImportItem(url=url_str, name=e.name, status="error", error=str(exc)))
            errors += 1
        except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError) as exc:
            items.append(SourcesImportItem(url=url_str, name=e.name, status="skipped", error=str(exc)))
            skipped += 1
    await asyncio.to_thread(
        record_companion_activity_events_bulk,
        user_id=current_user.id,
        events=companion_events,
    )
    return SourcesImportResponse(
        items=items, total=(created + skipped + errors), created=created, skipped=skipped, errors=errors
    )


@router.post(
    "/sources/check-now",
    response_model=SourcesCheckNowResponse,
    summary="Manually check one or more sources now",
    dependencies=[Depends(rbac_rate_limit("watchlists.run"))],
)
async def check_sources_now(
    payload: SourcesCheckNowRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    source_ids: list[int] = []
    seen_ids: set[int] = set()
    for raw_id in payload.source_ids:
        source_id = int(raw_id)
        if source_id in seen_ids:
            continue
        seen_ids.add(source_id)
        source_ids.append(source_id)

    requested_watchlist_id = payload.watchlist_id
    if requested_watchlist_id is not None:
        _ensure_watchlist_exists(db, requested_watchlist_id)

    manual_job_name = (
        f"[System] Manual Source Refresh (Watchlist #{requested_watchlist_id})"
        if requested_watchlist_id is not None
        else "[System] Manual Source Refresh"
    )

    def _ensure_manual_refresh_job() -> int:
        list_kwargs: dict[str, Any] = {"q": manual_job_name, "limit": 50, "offset": 0}
        if requested_watchlist_id is not None:
            list_kwargs["watchlist_id"] = requested_watchlist_id
        rows, _ = db.list_jobs(**list_kwargs)
        for row in rows:
            if str(getattr(row, "name", "")) == manual_job_name and (
                requested_watchlist_id is None
                or getattr(row, "watchlist_id", None) == requested_watchlist_id
            ):
                return int(row.id)

        create_kwargs: dict[str, Any] = {
            "name": manual_job_name,
            "description": "System-managed job created automatically for Check Now actions.",
            "scope_json": json.dumps({"sources": []}),
            "schedule_expr": None,
            "schedule_timezone": "UTC",
            "active": False,
            "max_concurrency": 1,
            "per_host_delay_ms": 0,
            "retry_policy_json": None,
            "output_prefs_json": json.dumps({"ingest": {"persist_to_media_db": False}}),
            "job_filters_json": json.dumps({"filters": []}),
        }
        if requested_watchlist_id is not None:
            create_kwargs["watchlist_id"] = requested_watchlist_id
        created = db.create_job(**create_kwargs)
        return int(created.id)

    ordered_targets: list[tuple[int, Literal["active", "inactive", "not_found"]]] = []
    active_source_ids: list[int] = []

    # One batched pre-check fetch instead of one get_source per ID;
    # IDs missing from the map are treated as not_found, matching get_source's KeyError.
    try:
        precheck_map = db.get_sources_by_ids(source_ids)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        precheck_map = {}

    for source_id in source_ids:
        src = precheck_map.get(source_id)
        if src is None:
            ordered_targets.append((source_id, "not_found"))
            continue

        if int(getattr(src, "active", 0) or 0) != 1:
            ordered_targets.append((source_id, "inactive"))
            continue

        ordered_targets.append((source_id, "active"))
        active_source_ids.append(source_id)

    active_results: dict[int, SourceCheckNowItem] = {}
    run_id: int | None = None

    if active_source_ids:
        await _reader_request(watchlist_upgrade.require_reviewed, db)
        try:
            manual_job_id = await run_in_threadpool(_ensure_manual_refresh_job)
            run_result = await _pipeline.run_watchlist_job(
                int(current_user.id),
                manual_job_id,
                tenant_id=_resolve_request_tenant_id(current_user),
                source_ids_override=active_source_ids,
                companion_route="/api/v1/watchlists/sources/check-now",
            )
            raw_run_id = run_result.get("run_id") if isinstance(run_result, dict) else None
            run_id = int(raw_run_id) if raw_run_id is not None else None
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"watchlists.check_sources_now: run trigger failed for {active_source_ids}: {exc}")
            for source_id in active_source_ids:
                active_results[source_id] = SourceCheckNowItem(
                    source_id=source_id,
                    status="error",
                    detail="run_trigger_failed",
                )
        else:
            # One batched post-run refresh fetch instead of one get_source per ID.
            try:
                refreshed_map = db.get_sources_by_ids(active_source_ids)
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                refreshed_map = {}
            for source_id in active_source_ids:
                refreshed = refreshed_map.get(source_id)
                if refreshed is None:
                    active_results[source_id] = SourceCheckNowItem(
                        source_id=source_id,
                        status="error",
                        detail="check_failed",
                        run_id=run_id,
                    )
                    continue
                status_value = str(getattr(refreshed, "status", "") or "").lower()
                if status_value.startswith(("error", "partial:", "paused")) or status_value in {"deferred", "forum_disabled"}:
                    active_results[source_id] = SourceCheckNowItem(
                        source_id=source_id,
                        status="error",
                        detail=status_value or "check_failed",
                        last_scraped_at=getattr(refreshed, "last_scraped_at", None),
                        run_id=run_id,
                    )
                else:
                    active_results[source_id] = SourceCheckNowItem(
                        source_id=source_id,
                        status="ok",
                        last_scraped_at=getattr(refreshed, "last_scraped_at", None),
                        run_id=run_id,
                    )

    items: list[SourceCheckNowItem] = []
    success = 0
    failed = 0

    for source_id, target_status in ordered_targets:
        if target_status == "not_found":
            item = SourceCheckNowItem(
                source_id=source_id,
                status="not_found",
                detail="source_not_found",
            )
        elif target_status == "inactive":
            item = SourceCheckNowItem(
                source_id=source_id,
                status="inactive",
                detail="source_inactive",
            )
        else:
            item = active_results.get(
                source_id,
                SourceCheckNowItem(
                    source_id=source_id,
                    status="error",
                    detail="check_failed",
                    run_id=run_id,
                ),
            )

        items.append(item)
        if item.status == "ok":
            success += 1
        else:
            failed += 1

    return SourcesCheckNowResponse(
        items=items,
        total=len(items),
        success=success,
        failed=failed,
    )


# (moved above /sources/{source_id})


@router.get("/sources/{source_id}", response_model=Source, summary="Get source")
async def get_source(
    source_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: fetch a source from another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    try:
        r = target_db.get_source(source_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="source_not_found") from None
    return _source_response_from_row(target_db, r)


@router.get(
    "/sources/{source_id}/seen",
    response_model=SourceSeenStats,
    summary="Get per-source dedup/seen state",
)
async def get_source_seen_stats(
    source_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: inspect seen state for another user ID.",
    ),
    keys_limit: int = Query(
        0,
        ge=0,
        le=200,
        description="Include up to N recent seen keys (0 disables key list).",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    resolved_user_id = await _resolve_target_watchlists_user_id(current_user, target_user_id)
    target_db = _resolve_watchlists_db_for_target_user(current_user, db, resolved_user_id)
    try:
        src = target_db.get_source(source_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="source_not_found") from None
    stats = target_db.get_seen_item_stats(source_id)
    recent_keys: list[str] = []
    if keys_limit > 0:
        recent_keys = target_db.list_seen_item_keys(source_id, limit=keys_limit)
    return SourceSeenStats(
        source_id=int(source_id),
        user_id=int(resolved_user_id),
        seen_count=int(stats.get("seen_count") or 0),
        latest_seen_at=stats.get("latest_seen_at"),
        defer_until=getattr(src, "defer_until", None),
        consec_not_modified=getattr(src, "consec_not_modified", None),
        consec_errors=int(getattr(src, "consec_errors", 0) or 0),
        last_success_at=getattr(src, "last_success_at", None),
        recent_keys=recent_keys,
    )


@router.delete(
    "/sources/{source_id}/seen",
    response_model=SourceSeenResetResponse,
    summary="Clear per-source dedup/seen state",
)
async def clear_source_seen_state(
    source_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: clear seen state for another user ID.",
    ),
    clear_backoff: bool = Query(
        True,
        description="Also clear source defer/backoff state when true.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    resolved_user_id = await _resolve_target_watchlists_user_id(current_user, target_user_id)
    target_db = _resolve_watchlists_db_for_target_user(current_user, db, resolved_user_id)
    try:
        target_db.get_source(source_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="source_not_found") from None
    cleared = target_db.clear_seen_items(source_id)
    cleared_backoff = False
    if clear_backoff:
        cleared_backoff = target_db.reset_source_backoff_state(source_id)
    return SourceSeenResetResponse(
        source_id=int(source_id),
        user_id=int(resolved_user_id),
        cleared=int(cleared),
        cleared_backoff=bool(cleared_backoff),
    )


def _format_selector_diagnostic(issue: Any) -> str:
    """Format selector validation output into one concise preview diagnostic."""
    return _core_format_selector_diagnostic(issue)


def _format_fetch_diagnostic_error(error: Any) -> str | None:
    """Format a fetch failure for user-visible source-test diagnostics."""
    return _core_format_fetch_diagnostic_error(error)


def _apply_fetch_diagnostic_events(
    diagnostics: SourcePreviewDiagnostics,
    events: list[dict[str, Any]],
) -> None:
    """Copy the first meaningful fetch status/error observation onto diagnostics."""
    _core_apply_fetch_diagnostic_events(diagnostics, events)


def _infer_source_dedupe_preview_key(rules: dict[str, Any]) -> str:
    """Infer which scrape-rule field will likely provide item identity."""
    return _core_infer_source_dedupe_preview_key(rules)


def _build_source_preview_diagnostics(
    *,
    fetch_mode: str,
    scrape_rules: dict[str, Any] | None = None,
    fetch_status: int | None = None,
    fetch_error: Any = None,
) -> SourcePreviewDiagnostics:
    """Build optional source-test diagnostics without changing preview item behavior."""
    return _core_build_source_preview_diagnostics(
        fetch_mode=fetch_mode,
        scrape_rules=scrape_rules,
        fetch_status=fetch_status,
        fetch_error=fetch_error,
    )


async def _build_source_preview_response(
    *,
    source_id: int,
    source_url: str,
    source_type: str,
    settings: dict[str, Any] | None,
    limit: int,
    tenant_id: str = "default",
    etag: str | None = None,
    last_modified: str | None = None,
) -> PreviewResponse:
    try:
        result = await _core_build_source_preview(
            source_id=source_id,
            source_url=source_url,
            source_type=source_type,
            settings=settings,
            limit=limit,
            tenant_id=tenant_id,
            etag=etag,
            last_modified=last_modified,
        )
    except (_SourceValidationError, _SourcePreviewError, ValueError, EgressPolicyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ConnectionError, TimeoutError, OSError, NetworkError) as exc:
        logger.warning(f"Source preview network failure for source_id={source_id}: {exc}")
        raise HTTPException(status_code=502, detail="Could not reach the feed URL right now.") from exc
    return PreviewResponse(
        feed_title=result.feed_title,
        items=[PreviewItem.model_validate(item.model_dump()) for item in result.items],
        total=result.total,
        pagination=build_offset_pagination_meta(
            limit=limit,
            offset=0,
            total=result.total,
            count=result.total,
            has_more=False,
        ),
        ingestable=result.ingestable,
        filtered=result.filtered,
        diagnostics=result.diagnostics,
    )


@router.post("/sources/test", response_model=PreviewResponse, summary="Test draft source and preview items")
async def test_source_draft(
    payload: SourceTestRequest = Body(...),
    limit: int = Query(20, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    _db=Depends(get_watchlists_db_for_user),
):
    return await _build_source_preview_response(
        source_id=0,
        source_url=str(payload.url),
        source_type=str(payload.source_type),
        settings=payload.settings or {},
        limit=limit,
        tenant_id=_resolve_request_tenant_id(current_user),
    )


@router.post("/sources/{source_id}/test", response_model=PreviewResponse, summary="Test source and preview items")
async def test_source(
    source_id: int = Path(..., ge=1),
    limit: int = Query(20, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        src = db.get_source(source_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="source_not_found") from None

    settings: dict[str, Any] = {}
    try:
        settings = json.loads(src.settings_json or "{}") if getattr(src, "settings_json", None) else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        settings = {}

    return await _build_source_preview_response(
        source_id=int(source_id),
        source_url=str(src.url),
        source_type=str(getattr(src, "source_type", "")),
        settings=settings,
        limit=limit,
        tenant_id=_resolve_request_tenant_id(current_user),
        etag=getattr(src, "etag", None),
        last_modified=getattr(src, "last_modified", None),
    )


@router.patch("/sources/{source_id}", response_model=Source, summary="Update source")
async def update_source(
    source_id: int = Path(..., ge=1),
    payload: SourceUpdateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    response: Response = None,  # type: ignore[assignment]
):
    # Determine target source_type/url for validation
    try:
        existing = db.get_source(source_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="source_not_found") from None
    target_type = (
        str(payload.source_type) if (getattr(payload, "source_type", None) is not None) else str(existing.source_type)
    )
    target_url = str(payload.url) if (getattr(payload, "url", None) is not None) else str(existing.url)
    _raise_if_forum_disabled(target_type)
    activity_patch = payload.model_dump(exclude_unset=True)
    patch = dict(activity_patch)
    editing_feed_address = payload.url is not None or payload.source_type is not None
    if target_type == "rss" and editing_feed_address:
        normalized = _normalize_source_url(target_url, target_type, response)
        if target_type != existing.source_type or normalized != existing.url:
            if reason := await feed_validation_error(normalized, getattr(current_user, "tenant_id", None) or "default"):
                raise APIValidationError(reason)
        if normalized != target_url:
            # A type-only edit can also normalize a previously stored YouTube URL.
            patch["url"] = normalized
            activity_patch["url"] = normalized
    group_ids = patch.pop("group_ids", None)
    if group_ids is not None:
        group_ids = _validate_group_ids(db, group_ids)
    if "settings" in patch:
        patch["settings_json"] = json.dumps(patch.pop("settings")) if patch.get("settings") is not None else None
    # Coerce pydantic types to primitives for DB layer
    if "url" in patch and patch["url"] is not None:
        with contextlib.suppress(_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
            patch["url"] = str(patch["url"])
    try:
        row = db.update_source(source_id, patch, expected_source=existing if editing_feed_address else None)
    except WatchlistSourceConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # tags replacement
    if payload.tags is not None:
        try:
            tags = db.set_source_tags(source_id, payload.tags)
            row.tags = tags  # type: ignore[attr-defined]
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            pass
    if group_ids is not None:
        try:
            db.set_source_groups(source_id, group_ids)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            logger.exception(
                "watchlists.update_source: failed to set source groups "
                f"(source_id={source_id}, group_ids={group_ids})"
            )
    source = _source_response_from_row(db, row)
    if activity_patch:
        record_watchlist_source_updated(
            user_id=current_user.id,
            source=source,
            patch=activity_patch,
            event_timestamp=_watchlists_event_timestamp(),
        )
    return source


@router.delete(
    "/sources/{source_id}",
    response_model=SourceDeleteResponse,
    summary="Delete source with reversible window",
)
async def delete_source(
    source_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    existing_source = None
    try:
        existing_source = _source_response_from_row(db, db.get_source(source_id))
    except KeyError:
        existing_source = None
    try:
        ok, restore_expires_at = db.delete_source_reversible(
            source_id,
            undo_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not ok or not restore_expires_at:
        raise HTTPException(status_code=404, detail="source_not_found")
    if existing_source is not None:
        record_watchlist_source_deleted(
            user_id=current_user.id,
            source=existing_source,
            event_timestamp=_watchlists_event_timestamp(),
            restore_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
        )
    return SourceDeleteResponse(
        success=True,
        source_id=int(source_id),
        restore_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
        restore_expires_at=restore_expires_at,
    )


@router.post("/sources/{source_id}/restore", response_model=Source, summary="Restore recently deleted source")
async def restore_source(
    source_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        row = await run_in_threadpool(db.restore_source, source_id)
    except KeyError as exc:
        code = str(exc.args[0]) if exc.args else "source_restore_not_found"
        if code == "source_restore_expired":
            raise HTTPException(status_code=410, detail=code) from None
        raise HTTPException(status_code=404, detail=code) from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc) or "source_restore_conflict") from exc
    source = await run_in_threadpool(_source_response_from_row, db, row)
    await run_in_threadpool(
        record_watchlist_source_restored,
        user_id=current_user.id,
        source=source,
        event_timestamp=_watchlists_event_timestamp(),
    )
    return source


@router.post(
    "/sources/bulk",
    response_model=SourcesBulkCreateResponse,
    summary="Bulk create sources with per-entry status",
    description=(
        "Creates multiple sources and returns per-entry status. "
        "Each item is either created or returns an error with reason.\n\n"
        "RSS sources must serve a supported RSS or Atom document. "
        'When `source_type="rss"` and the URL is a YouTube link, only canonical RSS feeds '
        "are accepted (e.g., https://www.youtube.com/feeds/videos.xml?channel_id=..., playlist_id=..., user=...). "
        "Non-feed YouTube URLs are rejected per-entry with error `invalid_youtube_rss_url`. "
        "Tags must be non-empty strings; invalid tags are rejected per-entry with `invalid_tag_names`."
    ),
)
async def bulk_create_sources(
    payload: SourcesBulkCreateRequest,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    items: list[SourcesBulkCreateItem] = []
    companion_events: list[dict[str, Any]] = []
    created_count = 0
    errors_count = 0
    prepared: list[tuple[SourceCreateRequest, str, str | None]] = []
    for s in payload.sources:
        url_str = str(s.url)
        try:
            _raise_if_forum_disabled(s.source_type)
            url_str = _normalize_source_url(url_str, s.source_type)
            invalid_tags = [tag for tag in s.tags or [] if not tag.strip()]
            if invalid_tags:
                raise HTTPException(status_code=400, detail=f"invalid_tag_names: {invalid_tags}")
            if s.group_ids is not None:
                _validate_group_ids(db, s.group_ids)
            _ensure_watchlist_exists(db, s.watchlist_id)
        except HTTPException as exc:
            prepared.append((s, url_str, str(exc.detail)))
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
            logger.debug(f"bulk_create_sources: group validation error for {s.name}: {exc}")
            prepared.append((s, url_str, "group_validation_failed"))
        else:
            prepared.append((s, url_str, None))

    feed_errors = await feed_validation_errors(
        (url for s, url, error in prepared if s.source_type == "rss" and error is None),
        getattr(current_user, "tenant_id", None) or "default",
    )
    for s, url_str, local_error in prepared:
        error = local_error or (feed_errors.get(url_str) if s.source_type == "rss" else None)
        if error:
            items.append(
                SourcesBulkCreateItem(name=s.name, url=str(s.url), status="error", error=error, source_type=s.source_type)
            )
            errors_count += 1
            continue

        try:
            row = db.create_source(
                name=s.name,
                url=url_str,
                source_type=str(s.source_type),
                active=s.active,
                settings_json=(json.dumps(s.settings) if s.settings else None),
                tags=s.tags or [],
                group_ids=s.group_ids or [],
                watchlist_id=s.watchlist_id,
            )
            if getattr(row, "was_created", False):
                companion_events.append(
                    build_watchlist_source_bulk_import_activity(
                        source=row,
                        operation="bulk_create",
                        route="/api/v1/watchlists/sources/bulk",
                        surface="api.watchlists.sources.bulk",
                    )
                )
            # Echo request name for stable per-entry mapping, even on idempotent creates
            items.append(
                SourcesBulkCreateItem(
                    id=row.id,
                    name=s.name,
                    url=row.url,
                    status="created",
                    source_type=row.source_type,  # type: ignore[assignment]
                    was_created=row.was_created,
                    was_attached=row.was_attached,
                )
            )
            created_count += 1
        except WatchlistSourceConflictError as exc:
            items.append(
                SourcesBulkCreateItem(name=s.name, url=str(s.url), status="error", error=str(exc), source_type=s.source_type)
            )
            errors_count += 1
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as e:
            logger.debug(f"bulk create error: {e}")
            items.append(
                SourcesBulkCreateItem(
                    name=s.name,
                    url=str(s.url),
                    status="error",
                    error="source_create_failed",
                    source_type=str(s.source_type),
                )
            )
            errors_count += 1

    await asyncio.to_thread(
        record_companion_activity_events_bulk,
        user_id=current_user.id,
        events=companion_events,
    )
    return SourcesBulkCreateResponse(
        items=items,
        total=len(items),
        created=created_count,
        errors=errors_count,
    )


# --------------------
# Tags
# --------------------
@router.get("/tags", response_model=TagsListResponse, summary="List tags")
async def list_tags(
    q: str | None = Query(None),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    limit = size
    offset = (page - 1) * limit
    rows, total = db.list_tags(q=q, limit=limit, offset=offset)
    items = [Tag(id=r.id, name=r.name) for r in rows]
    return TagsListResponse(
        items=items,
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
        ),
    )


# --------------------
# Groups
# --------------------
@router.post("/groups", response_model=Group, summary="Create group")
async def create_group(
    payload: GroupCreateRequest,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        row = db.create_group(
            name=payload.name, description=payload.description, parent_group_id=payload.parent_group_id
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        raise HTTPException(status_code=400, detail="group_create_failed") from None
    return Group(id=row.id, name=row.name, description=row.description, parent_group_id=row.parent_group_id)


@router.get("/groups", response_model=GroupsListResponse, summary="List groups")
async def list_groups(
    q: str | None = Query(None),
    watchlist_id: int | None = Query(None, ge=1),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    limit = size
    offset = (page - 1) * limit
    _ensure_watchlist_exists(db, watchlist_id)
    rows, total = db.list_groups(q=q, limit=limit, offset=offset)
    counts_by_group = db.count_sources_by_group_ids([int(r.id) for r in rows], watchlist_id=watchlist_id)
    items = [
        Group(
            id=r.id,
            name=r.name,
            description=r.description,
            parent_group_id=r.parent_group_id,
            source_count=counts_by_group.get(int(r.id), 0),
        )
        for r in rows
    ]
    return GroupsListResponse(
        items=items,
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
        ),
    )


@router.patch("/groups/{group_id}", response_model=Group, summary="Update group")
async def update_group(
    group_id: int = Path(..., ge=1),
    payload: GroupUpdateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        row = db.update_group(group_id, payload.model_dump(exclude_unset=True))
    except KeyError:
        raise HTTPException(status_code=404, detail="group_not_found") from None
    return Group(id=row.id, name=row.name, description=row.description, parent_group_id=row.parent_group_id)


@router.delete("/groups/{group_id}", summary="Delete group")
async def delete_group(
    group_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    ok = db.delete_group(group_id)
    if not ok:
        raise HTTPException(status_code=404, detail="group_not_found")
    return {"success": True}


# --------------------
# Jobs and runs
# --------------------
@router.get("/settings", summary="Get watchlists defaults")
async def get_watchlist_settings(
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
) -> dict[str, Any]:
    """Return watchlists runtime defaults and active backend type for the current user."""
    backend_label = "sqlite"
    backend_type = getattr(getattr(db, "backend", None), "backend_type", None)
    backend_name = str(getattr(backend_type, "name", "") or "").lower()
    if "postgres" in backend_name:
        backend_label = "postgres"
    require_include_default = False
    try:
        require_include_default = bool(await org_requires_include_default())
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        require_include_default = False
    return {
        "default_output_ttl_seconds": DEFAULT_OUTPUT_TTL_SECONDS,
        "temporary_output_ttl_seconds": TEMP_OUTPUT_TTL_SECONDS,
        "forums_enabled": _forums_enabled(),
        "forum_default_top_n": _forum_default_top_n(),
        "sharing_mode": _watchlists_sharing_mode(),
        "watchlists_backend": backend_label,
        "require_include_default": require_include_default,
    }


_STARTER_SCHEDULE_CRON: dict[str, str | None] = {
    "daily": "0 8 * * *",
    "weekdays": "0 8 * * MON-FRI",
    "hourly": "0 * * * *",
    "none": None,
}


@router.get(
    "/starter-lists",
    response_model=StarterListsResponse,
    summary="List curated Watchlists starter feed packs",
    dependencies=[Depends(rbac_rate_limit("watchlists.read"))],
)
async def list_starter_lists(
    domain: WatchlistDomain | None = Query(None),
    q: str | None = Query(None),
    watchlist_id: int | None = Query(None, ge=1),
    current_user: User = Depends(get_request_user),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> StarterListsResponse:
    _ = current_user
    try:
        catalog = _load_starter_lists_catalog()
    except _StarterListsUnavailableError:
        raise HTTPException(status_code=503, detail="starter_lists_unavailable") from None

    watchlist_urls: list[str] | tuple[str, ...] = ()
    if watchlist_id is not None:
        _ensure_watchlist_exists(db, watchlist_id)
        watchlist_urls = db.list_source_urls(watchlist_id=watchlist_id)

    all_user_urls = db.list_source_urls()
    packs = _filter_and_annotate_starter_packs(
        catalog,
        domain=domain,
        q=q,
        all_user_urls=all_user_urls,
        watchlist_urls=watchlist_urls,
    )
    return StarterListsResponse(
        schema_version=catalog.schema_version,
        packs=packs,  # type: ignore[arg-type]  # Pydantic validates the annotated starter pack dictionaries
        total=len(packs),
    )


@router.post(
    "/starter-lists/{pack_id}/apply",
    response_model=StarterListApplyResponse,
    summary="Apply a curated starter pack to a new or existing Watchlist",
    dependencies=[Depends(rbac_rate_limit("watchlists.create"))],
)
async def apply_starter_list(
    pack_id: str = Path(..., min_length=1, max_length=128),
    payload: StarterListApplyRequest = Body(default_factory=StarterListApplyRequest),
    current_user: User = Depends(get_request_user),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> StarterListApplyResponse:
    # 1. Strict pre-mutation validation (all checks before any DB write)
    try:
        catalog = _load_starter_lists_catalog()
    except _StarterListsUnavailableError:
        raise HTTPException(status_code=503, detail="starter_lists_unavailable") from None

    pack = _get_starter_pack_by_id(catalog, pack_id)
    if pack is None:
        raise HTTPException(status_code=404, detail="starter_pack_not_found")

    if (
        payload.target_watchlist_id is not None
        and payload.watchlist_name is not None
        and payload.watchlist_name.strip()
    ):
        raise HTTPException(status_code=400, detail="ambiguous_target_watchlist")

    if payload.target_watchlist_id is None and payload.watchlist_name is not None and not payload.watchlist_name.strip():
        raise HTTPException(status_code=400, detail="invalid_watchlist_name")

    target_watchlist_row: Any | None = None
    if payload.target_watchlist_id is not None:
        try:
            target_watchlist_row = db.get_watchlist(int(payload.target_watchlist_id))
        except KeyError:
            raise HTTPException(status_code=404, detail="watchlist_not_found") from None

    pack_feeds_by_norm = {_normalize_starter_url(feed.url): feed for feed in pack.feeds}
    if payload.selected_urls is None:
        selected_feeds = list(pack.feeds)
    else:
        if not payload.selected_urls:
            raise HTTPException(status_code=400, detail="no_feeds_selected")
        selected_feeds = []
        seen_norms: set[str] = set()
        for raw_url in payload.selected_urls:
            try:
                norm_url = _normalize_starter_url(raw_url)
            except _SourceValidationError:
                raise HTTPException(status_code=400, detail="starter_feed_not_in_pack") from None
            matched_feed = pack_feeds_by_norm.get(norm_url)
            if matched_feed is None:
                raise HTTPException(status_code=400, detail="starter_feed_not_in_pack")
            if norm_url not in seen_norms:
                seen_norms.add(norm_url)
                selected_feeds.append(matched_feed)

    cron_expr: str | None = None
    tz = "UTC"
    if payload.create_monitor:
        effective_preset = payload.schedule_preset or pack.recommended_schedule
        if effective_preset not in _STARTER_SCHEDULE_CRON:
            raise HTTPException(status_code=400, detail="invalid_schedule_preset")
        cron_expr = _STARTER_SCHEDULE_CRON[effective_preset]
        tz = (payload.timezone or "UTC").strip()
        try:
            ZoneInfo(tz)
        except (ZoneInfoNotFoundError, ValueError):
            raise HTTPException(status_code=400, detail="invalid_timezone") from None

    # 2. Resolve or create target watchlist
    if target_watchlist_row is not None:
        watchlist_row = target_watchlist_row
        created_watchlist = False
    else:
        desired_name = (payload.watchlist_name or pack.name).strip()
        existing_wl = (
            db.find_active_watchlist_by_name(desired_name)
            if payload.reuse_existing_watchlist_by_name
            else None
        )
        if existing_wl is not None:
            watchlist_row = existing_wl
            created_watchlist = False
        else:
            objective_text = (
                payload.objective.strip()
                if payload.objective is not None and payload.objective.strip()
                else pack.default_objective
            ) or None
            watchlist_row = db.create_watchlist(
                name=desired_name,
                description=pack.description,
                objective=objective_text,
                domain=pack.domain,
                status="active",
                priority=payload.priority or "medium",
                tags=list(pack.tags),
            )
            created_watchlist = True

    # 3. Create or attach selected sources non-clobberingly
    sources_created = 0
    sources_existing = 0
    applied_rows: list[Any] = []
    for feed in selected_feeds:
        row, was_created = _create_or_attach_source_non_clobbering(
            db,
            name=feed.name,
            url=feed.url,
            source_type=feed.source_type,
            active=True,
            settings_json=None,
            tags=list(feed.tags),
            group_ids=None,
            watchlist_id=int(watchlist_row.id),
        )
        applied_rows.append(row)
        if was_created:
            sources_created += 1
            try:
                record_watchlist_source_created(user_id=current_user.id, source=row)
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug("starter list source telemetry skipped: {}", type(exc).__name__)
        else:
            sources_existing += 1

    # 4. Optionally create monitor job + register schedule
    monitor_job: Job | None = None
    if payload.create_monitor:
        job_row = db.create_job(
            name=f"{watchlist_row.name} monitor",
            description=pack.description,
            scope_json=json.dumps({"sources": [int(r.id) for r in applied_rows]}),
            schedule_expr=cron_expr,
            schedule_timezone=tz,
            active=True,
            max_concurrency=None,
            per_host_delay_ms=None,
            retry_policy_json="{}",
            output_prefs_json="{}",
            watchlist_id=int(watchlist_row.id),
        )
        job_row = _register_watchlist_job_schedule(db, job_row, current_user)
        monitor_job = _job_response_from_row(job_row)

    return StarterListApplyResponse(
        watchlist=_watchlist_response_from_row(watchlist_row),
        created_watchlist=created_watchlist,
        sources_created=sources_created,
        sources_existing=sources_existing,
        sources=[_source_response_from_row(db, row) for row in applied_rows],
        monitor_job=monitor_job,
    )


@router.post(
    "/telemetry/onboarding",
    response_model=WatchlistOnboardingTelemetryIngestResponse,
    summary="Record watchlists onboarding telemetry event",
)
async def record_watchlists_onboarding_telemetry(
    payload: WatchlistOnboardingTelemetryIngestRequest,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
) -> WatchlistOnboardingTelemetryIngestResponse:
    """Record a single onboarding telemetry event and return accept/reject outcome."""
    _ = current_user
    try:
        result = db.record_onboarding_event(
            session_id=payload.session_id,
            event_type=payload.event_type,
            event_at=payload.event_at,
            details=payload.details,
        )
        accepted = bool(result.get("accepted"))
        code = result.get("code")
        _watchlists_telemetry_metrics.record_onboarding_ingest_result("accepted" if accepted else "rejected")
        return WatchlistOnboardingTelemetryIngestResponse(accepted=accepted, code=code)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        logger.debug("watchlists onboarding telemetry ingest failed")
        _watchlists_telemetry_metrics.record_onboarding_ingest_result("error")
        return WatchlistOnboardingTelemetryIngestResponse(
            accepted=False,
            code="onboarding_telemetry_ingest_failed",
        )


@router.get(
    "/telemetry/onboarding/summary",
    response_model=WatchlistOnboardingTelemetrySummaryResponse,
    summary="Summarize watchlists onboarding telemetry",
)
async def get_watchlists_onboarding_telemetry_summary(
    since: str | None = Query(default=None),
    until: str | None = Query(default=None),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
) -> WatchlistOnboardingTelemetrySummaryResponse:
    """Summarize onboarding telemetry counters/rates/timings for an optional time window."""
    started = time.perf_counter()
    status_label = "ok"
    try:
        summary = db.summarize_onboarding_events(since=since, until=until)
        return WatchlistOnboardingTelemetrySummaryResponse(
            counters=summary.get("counters", {}),
            rates=summary.get("rates", {}),
            timings=summary.get("timings", {}),
            since=since,
            until=until,
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        status_label = "error"
        logger.error("watchlists onboarding telemetry summary failed")
        raise HTTPException(
            status_code=500,
            detail="watchlists_onboarding_telemetry_summary_failed",
        ) from exc
    finally:
        _watchlists_telemetry_metrics.record_summary_request(
            "onboarding_summary",
            status_label,
            time.perf_counter() - started,
        )


@router.get(
    "/telemetry/rc-summary",
    response_model=WatchlistRcTelemetrySummaryResponse,
    summary="Get combined watchlists RC telemetry summary",
)
async def get_watchlists_rc_telemetry_summary(
    since: str | None = Query(default=None),
    until: str | None = Query(default=None),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
) -> WatchlistRcTelemetrySummaryResponse:
    """Return combined onboarding, IA, and UC2 backend telemetry for RC reporting."""
    started = time.perf_counter()
    status_label = "ok"
    try:
        onboarding = db.summarize_onboarding_events(since=since, until=until)
        ia_items = db.summarize_ia_experiment_events(since=since, until=until)
        ia_summary = _normalize_ia_summary(ia_items)

        completed_run_ids = db.list_completed_run_ids(since=since, until=until)
        completed_runs = len(completed_run_ids)
        text_output_success_runs = 0
        audio_output_success_runs = 0

        for run_id in completed_run_ids:
            run_outputs, _ = collections_db.list_output_artifacts(
                run_id=run_id,
                limit=200,
                offset=0,
                metadata_origin="watchlists",
            )
            has_text_output = False
            has_audio_output = False
            for output in run_outputs:
                output_type = str(getattr(output, "type", "") or "").strip().lower()
                output_format = str(getattr(output, "format", "") or "").strip().lower()
                is_audio = output_format == "mp3" or output_type in {"tts_audio", "audio_briefing"}
                if is_audio:
                    has_audio_output = True
                else:
                    has_text_output = True
            if has_text_output:
                text_output_success_runs += 1
            if has_audio_output:
                audio_output_success_runs += 1

        uc2_backend = {
            "completed_runs": int(completed_runs),
            "text_output_success_runs": int(text_output_success_runs),
            "audio_output_success_runs": int(audio_output_success_runs),
            "first_output_success_rate": _safe_ratio(text_output_success_runs, completed_runs),
            "audio_output_success_rate": _safe_ratio(audio_output_success_runs, completed_runs),
        }

        onboarding_summary = WatchlistOnboardingTelemetrySummaryResponse(
            counters=onboarding.get("counters", {}),
            rates=onboarding.get("rates", {}),
            timings=onboarding.get("timings", {}),
            since=since,
            until=until,
        )
        thresholds = _build_thresholds(onboarding_summary=onboarding, uc2_backend=uc2_backend)

        return WatchlistRcTelemetrySummaryResponse(
            onboarding=onboarding_summary,
            uc2_backend=uc2_backend,
            ia_experiment=ia_summary,
            baseline=dict(_WATCHLISTS_UX_BASELINE),
            thresholds=thresholds,
            since=since,
            until=until,
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        status_label = "error"
        logger.error("watchlists RC telemetry summary failed")
        raise HTTPException(status_code=500, detail="watchlists_rc_telemetry_summary_failed") from exc
    finally:
        _watchlists_telemetry_metrics.record_summary_request(
            "rc_summary",
            status_label,
            time.perf_counter() - started,
        )


@router.post(
    "/telemetry/ia-experiment",
    response_model=WatchlistIaExperimentTelemetryIngestResponse,
    summary="Record watchlists IA experiment telemetry",
)
async def record_watchlists_ia_experiment_telemetry(
    payload: WatchlistIaExperimentTelemetryIngestRequest,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    accepted = False
    try:
        accepted = db.record_ia_experiment_event(
            variant=payload.variant,
            session_id=payload.session_id,
            previous_tab=payload.previous_tab,
            current_tab=payload.current_tab,
            transitions=payload.transitions,
            visited_tabs=payload.visited_tabs,
            first_seen_at=payload.first_seen_at,
            last_seen_at=payload.last_seen_at,
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        logger.debug("watchlists IA telemetry ingest failed")
        accepted = False
    return WatchlistIaExperimentTelemetryIngestResponse(accepted=bool(accepted))


@router.get(
    "/telemetry/ia-experiment/summary",
    response_model=WatchlistIaExperimentTelemetrySummaryResponse,
    summary="Summarize watchlists IA experiment telemetry",
)
async def get_watchlists_ia_experiment_telemetry_summary(
    since: str | None = Query(default=None),
    until: str | None = Query(default=None),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        items = db.summarize_ia_experiment_events(since=since, until=until)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error("watchlists IA telemetry summary failed")
        raise HTTPException(status_code=500, detail="watchlists_ia_telemetry_summary_failed") from exc
    return WatchlistIaExperimentTelemetrySummaryResponse(items=items, since=since, until=until)


@router.post("/jobs", response_model=Job, summary="Create job")
async def create_job(
    payload: JobCreateRequest,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    ingest_prefs = payload.ingest_prefs.model_dump(exclude_none=True) if payload.ingest_prefs else None
    output_prefs = _merge_output_prefs(payload.output_prefs or {}, ingest_prefs)
    _validate_raw_delivery_config(output_prefs)
    output_prefs = normalize_briefing_output_prefs(
        output_prefs,
        scheduled=bool(payload.schedule_expr),
    ).output_prefs
    _validate_job_request(
        scope=payload.scope or {},
        schedule_expr=payload.schedule_expr,
        timezone=payload.timezone,
        output_prefs=output_prefs,
    )
    _ensure_watchlist_exists(db, payload.watchlist_id)
    try:
        jf_json = None
        try:
            if payload.job_filters and isinstance(payload.job_filters.model_dump(), dict):
                jf_json = json.dumps(payload.job_filters.model_dump())
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            jf_json = None
        row = db.create_job(
            name=payload.name,
            description=payload.description,
            scope_json=json.dumps(payload.scope or {}),
            schedule_expr=payload.schedule_expr,
            schedule_timezone=payload.timezone,
            active=payload.active,
            max_concurrency=payload.max_concurrency,
            per_host_delay_ms=payload.per_host_delay_ms,
            retry_policy_json=json.dumps(payload.retry_policy or {}),
            output_prefs_json=json.dumps(output_prefs),
            job_filters_json=jf_json,
            watchlist_id=payload.watchlist_id,
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"create_job failed: {e}")
        raise HTTPException(status_code=400, detail="job_create_failed") from e
    row = _register_watchlist_job_schedule(db, row, current_user)
    return _job_response_from_row(row)


@router.post(
    "/jobs/{job_id}/preview",
    response_model=PreviewResponse,
    summary="Preview candidates and filter decisions without ingestion",
)
async def preview_job(
    job_id: int = Path(..., ge=1),
    limit: int = Query(20, ge=1, le=200, description="Max candidates to return across all sources"),
    per_source: int = Query(10, ge=1, le=100, description="Max candidates per source"),
    include_content: bool = Query(False, description="Reserved; previews return summary only for now"),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        job = db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None

    # Resolve sources for job scope (IDs, tags, groups)
    scope = {}
    try:
        scope = json.loads(job.scope_json or "{}") if job.scope_json else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        scope = {}

    selected: dict[int, Any] = {}
    # One batched fetch for explicit scope source IDs instead of one get_source per ID,
    # skipping invalid IDs individually and preserving scope["sources"] order.
    scope_source_ids: list[int] = []
    for raw_sid in scope.get("sources", []) or []:
        try:
            scope_source_ids.append(int(raw_sid))
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            continue
    if scope_source_ids:
        try:
            scope_sources_by_id = db.get_sources_by_ids(scope_source_ids)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            scope_sources_by_id = {}
        for sid in scope_source_ids:
            r = scope_sources_by_id.get(sid)
            if r is not None and int(r.active or 0) == 1:
                selected[int(r.id)] = r
    tag_names = scope.get("tags") or []
    if tag_names:
        # Listing path: capped at _SOURCE_SCOPE_MAX (env-tunable) so tag
        # enrichment stays a single batched query per page.
        rows, _ = db.list_sources(q=None, tag_names=tag_names, limit=_SOURCE_SCOPE_MAX, offset=0)
        for r in rows:
            if int(r.active or 0) == 1:
                selected[int(r.id)] = r
    group_ids = scope.get("groups") or []
    if group_ids:
        try:
            rows = db.list_sources_by_group_ids(group_ids, limit=_SOURCE_SCOPE_MAX)
            for r in rows:
                if int(r.active or 0) == 1:
                    selected[int(r.id)] = r
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            pass
    sources = list(selected.values())

    # Load job filters and include-only gating default
    raw_filters = {}
    try:
        raw_filters = json.loads(job.job_filters_json or "{}") if getattr(job, "job_filters_json", None) else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        raw_filters = {}
    job_filters = _normalize_job_filters(raw_filters)

    include_rules_exist = any((str(f.get("action")) == "include") for f in job_filters)
    job_require_include = None
    if isinstance(raw_filters, dict) and raw_filters.get("require_include") is not None:
        try:
            job_require_include = bool(raw_filters.get("require_include"))
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            job_require_include = None
    org_default = await org_requires_include_default()
    effective_require_include = job_require_include if (job_require_include is not None) else org_default
    include_gating_active = bool(effective_require_include and include_rules_exist)

    # Collect candidates
    items: list[PreviewItem] = []
    total_ingestable = 0
    total_filtered = 0
    test_mode = _is_test_mode()

    for src in sources:
        if len(items) >= limit:
            break
        per_items: list[dict[str, Any]] = []
        try:
            if str(src.source_type).lower() == "rss":
                if test_mode:
                    per_items = [
                        {
                            "title": "Test Item",
                            "url": "https://example.com/test",
                            "summary": "Preview sample",
                            "published": datetime.now(timezone.utc).isoformat(),
                            "author": None,
                        }
                    ]
                else:
                    feed = await fetch_rss_feed(
                        str(src.url), etag=None, last_modified=None, tenant_id=str(current_user.id)
                    )
                    per_items = feed.get("items") or []
            else:
                if test_mode:
                    per_items = [
                        {
                            "title": "Site Item",
                            "url": getattr(src, "url", None) or "https://example.com/",
                            "summary": "Preview sample",
                            "content": "",
                            "author": None,
                        }
                    ]
                else:
                    cfg = {}
                    try:
                        cfg = json.loads(src.settings_json or "{}") if getattr(src, "settings_json", None) else {}
                    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                        cfg = {}
                    per_items = await _fetchers.fetch_site_items_with_rules(str(src.url), rules=cfg.get("scrape_rules") or {})
        except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, NetworkError) as exc:
            logger.debug(f"preview_job: fetch failed for source {src.id}: {exc}")
            per_items = []

        if per_items and len(per_items) > per_source:
            per_items = per_items[:per_source]

        for taken, it in enumerate(per_items):
            if len(items) >= limit or taken >= per_source:
                break
            title = it.get("title")
            link = it.get("url") or it.get("link")
            summary = it.get("summary") or it.get("content")
            published = it.get("published") or it.get("published_at")

            candidate = {
                "title": title,
                "summary": summary,
                "content": None,
                "author": it.get("author"),
                "published_at": published,
            }
            action, meta = _evaluate_filters(job_filters, candidate)
            # Determine final decision with include-only gating
            decision = "filtered" if action == "exclude" or include_gating_active and action != "include" else "ingest"
            flagged = action == "flag"
            if decision == "ingest":
                total_ingestable += 1
            else:
                total_filtered += 1
            items.append(
                PreviewItem(
                    source_id=int(src.id),
                    source_type=str(src.source_type),  # type: ignore[arg-type]
                    url=link,
                    title=title,
                    summary=summary if not include_content else summary,
                    published_at=published,
                    decision=decision,  # type: ignore[arg-type]
                    matched_action=action,  # type: ignore[arg-type]
                    matched_filter_key=(meta.get("key") if isinstance(meta, dict) else None),
                    matched_filter_id=(
                        int(meta["id"]) if isinstance(meta, dict) and meta.get("id") is not None else None
                    ),
                    matched_filter_type=(
                        meta.get("type") if isinstance(meta, dict) and isinstance(meta.get("type"), str) else None
                    ),  # type: ignore[arg-type]
                    flagged=flagged,
                )
            )

    total = len(items)
    return PreviewResponse(
        items=items,
        total=total,
        pagination=build_offset_pagination_meta(
            limit=limit,
            offset=0,
            total=total,
            count=total,
            has_more=False,
        ),
        ingestable=total_ingestable,
        filtered=total_filtered,
    )


@router.get("/jobs", response_model=JobsListResponse, summary="List jobs")
async def list_jobs(
    q: str | None = Query(None),
    watchlist_id: int | None = Query(None, ge=1),
    active: bool | None = Query(None, description="Filter jobs by active status"),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: list jobs for another user ID.",
    ),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    limit = size
    offset = (page - 1) * limit
    _ensure_watchlist_exists(target_db, watchlist_id)
    rows, total = target_db.list_jobs(
        q=q,
        limit=limit,
        offset=offset,
        watchlist_id=watchlist_id,
        active=active,
    )
    items: list[Job] = []
    for r in rows:
        output_prefs = _normalize_output_prefs(getattr(r, "output_prefs_json", None))
        ingest_prefs = output_prefs.get("ingest") if isinstance(output_prefs, dict) else None
        items.append(
            Job(
                id=r.id,
                name=r.name,
                description=r.description,
                watchlist_id=getattr(r, "watchlist_id", None),
                scope=(json.loads(r.scope_json or "{}")),
                schedule_expr=r.schedule_expr,
                timezone=r.schedule_timezone,
                active=bool(r.active),
                max_concurrency=r.max_concurrency,
                per_host_delay_ms=r.per_host_delay_ms,
                retry_policy=(json.loads(r.retry_policy_json or "{}")),
                output_prefs=output_prefs,
                ingest_prefs=ingest_prefs,
                job_filters=_normalize_filters_payload(getattr(r, "job_filters_json", None)),
                created_at=r.created_at,
                updated_at=r.updated_at,
                last_run_at=r.last_run_at,
                next_run_at=r.next_run_at,
            )
        )
    return JobsListResponse(
        items=items,
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
        ),
    )


@router.get("/jobs/{job_id}", response_model=Job, summary="Get job")
async def get_job(
    job_id: int = Path(..., ge=1),
    include_internal: bool = Query(False, description="Admin-only: include scheduler linkage fields"),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: fetch a job from another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    try:
        r = target_db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    is_admin = _is_runs_admin_user(current_user)
    output_prefs = _normalize_output_prefs(getattr(r, "output_prefs_json", None))
    ingest_prefs = output_prefs.get("ingest") if isinstance(output_prefs, dict) else None
    return Job(
        id=r.id,
        name=r.name,
        description=r.description,
        watchlist_id=getattr(r, "watchlist_id", None),
        scope=(json.loads(r.scope_json or "{}")),
        schedule_expr=r.schedule_expr,
        timezone=r.schedule_timezone,
        active=bool(r.active),
        max_concurrency=r.max_concurrency,
        per_host_delay_ms=r.per_host_delay_ms,
        retry_policy=(json.loads(r.retry_policy_json or "{}")),
        output_prefs=output_prefs,
        ingest_prefs=ingest_prefs,
        job_filters=(json.loads(r.job_filters_json or "{}") if getattr(r, "job_filters_json", None) else None),
        created_at=r.created_at,
        updated_at=r.updated_at,
        last_run_at=r.last_run_at,
        next_run_at=r.next_run_at,
        wf_schedule_id=(r.wf_schedule_id if include_internal and is_admin else None),
    )


@router.patch("/jobs/{job_id}", response_model=Job, summary="Update job")
async def update_job(
    job_id: int = Path(..., ge=1),
    payload: JobUpdateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    patch = payload.model_dump(exclude_unset=True)
    clearing_schedule = "schedule_expr" in patch and not (patch["schedule_expr"] or "").strip()
    if clearing_schedule:
        patch["schedule_expr"] = None
    try:
        current = db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    ingest_prefs = patch.pop("ingest_prefs", None)
    output_prefs = patch.pop("output_prefs", None) if "output_prefs" in patch else None
    if "timezone" in patch:
        patch["schedule_timezone"] = patch.pop("timezone")
    if "scope" in patch:
        patch["scope_json"] = json.dumps(patch.pop("scope") or {})
    if "retry_policy" in patch:
        patch["retry_policy_json"] = json.dumps(patch.pop("retry_policy") or {})
    if "job_filters" in patch:
        patch["job_filters_json"] = json.dumps(patch.pop("job_filters") or {})
    _ensure_watchlist_exists(db, patch.get("watchlist_id"))
    current_output_prefs = _normalize_output_prefs(getattr(current, "output_prefs_json", None))
    scheduled = bool(patch.get("schedule_expr", current.schedule_expr))
    if ingest_prefs is not None:
        if output_prefs is None:
            output_prefs = current_output_prefs
        output_prefs = _merge_output_prefs(output_prefs, ingest_prefs)
        _validate_raw_delivery_config(output_prefs)
        output_prefs = normalize_briefing_output_prefs(output_prefs, scheduled=scheduled).output_prefs
        patch["output_prefs_json"] = json.dumps(output_prefs)
    elif output_prefs is not None:
        _validate_raw_delivery_config(output_prefs)
        output_prefs = normalize_briefing_output_prefs(output_prefs or {}, scheduled=scheduled).output_prefs
        patch["output_prefs_json"] = json.dumps(output_prefs)
    current_scope = {}
    try:
        current_scope = json.loads(current.scope_json or "{}") if current.scope_json else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        current_scope = {}
    effective_scope = current_scope
    if "scope_json" in patch:
        try:
            effective_scope = json.loads(patch.get("scope_json") or "{}")
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            effective_scope = {}

    effective_schedule_expr = patch.get("schedule_expr", current.schedule_expr)
    effective_timezone = patch.get("schedule_timezone", current.schedule_timezone)

    effective_output_prefs = current_output_prefs
    if "output_prefs_json" in patch:
        try:
            effective_output_prefs = _normalize_output_prefs(patch.get("output_prefs_json"))
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            effective_output_prefs = {}

    previous_feed_schedule = current_output_prefs.get("collections_schedule")
    if (
        "schedule_expr" in patch
        and effective_schedule_expr != current.schedule_expr
        and isinstance(previous_feed_schedule, dict)
    ):
        edited_feed_schedule = effective_output_prefs.get("collections_schedule")
        effective_output_prefs = {
            **effective_output_prefs,
            "collections_schedule": {
                **previous_feed_schedule,
                **(edited_feed_schedule if isinstance(edited_feed_schedule, dict) else {}),
                "mode": "manual",
            },
        }
        patch["output_prefs_json"] = json.dumps(effective_output_prefs)

    _validate_job_request(
        scope=effective_scope if "scope_json" in patch else None,
        schedule_expr=effective_schedule_expr,
        timezone=effective_timezone,
        output_prefs=effective_output_prefs if "output_prefs_json" in patch else None,
        enforce_scope="scope_json" in patch,
        enforce_schedule=("schedule_expr" in patch or "schedule_timezone" in patch),
        enforce_email_recipients="output_prefs_json" in patch,
    )
    if patch.get("schedule_expr"):
        from tldw_Server_API.app.services.workflows_scheduler import delete_retired_watchlist_schedule

        try:
            delete_retired_watchlist_schedule(current, patch["schedule_expr"])
        except (_DatabaseError, *_WATCHLISTS_NONCRITICAL_EXCEPTIONS) as exc:
            raise HTTPException(status_code=503, detail="job_schedule_cleanup_pending") from exc

    schedule_edit = any(k in patch for k in ("schedule_expr", "schedule_timezone", "active"))
    try:
        r = db.update_job(job_id, patch, expected_job=current if schedule_edit else None)
    except WatchlistJobChangedError:
        raise HTTPException(status_code=409, detail="job_schedule_changed") from None
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    except (_DatabaseError, OSError, sqlite3.Error) as exc:
        if not clearing_schedule:
            raise
        raise HTTPException(status_code=503, detail="job_schedule_clear_failed") from exc

    if clearing_schedule and current.wf_schedule_id:
        from tldw_Server_API.app.services.workflows_scheduler import delete_linked_watchlist_schedule

        # The job row already fenced this cron. Keep its old link until cleanup succeeds.
        try:
            delete_linked_watchlist_schedule(current)
            db.detach_cleared_job_schedule(job_id, current.wf_schedule_id)
            r = db.get_job(job_id)
        except (_DatabaseError, *_WATCHLISTS_NONCRITICAL_EXCEPTIONS) as exc:
            logger.warning("Watchlists: could not remove retired recurring schedule for job {}", job_id)
            raise HTTPException(status_code=503, detail="job_schedule_cleanup_pending") from exc
    try:
        if not clearing_schedule and any(k in patch for k in ("schedule_expr", "schedule_timezone")):
            next_run = _compute_next_run(r.schedule_expr, r.schedule_timezone)
            db.set_job_history(job_id, next_run_at=next_run, expected_job=r)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        if not clearing_schedule and r.schedule_expr and (schedule_edit or not r.wf_schedule_id):
            from tldw_Server_API.app.services.workflows_scheduler import register_watchlist_schedule

            register_watchlist_schedule(
                db, r,
                tenant_id=str(getattr(current_user, "tenant_id", "default")),
                timezone=_normalize_tz(r.schedule_timezone) or "UTC",
                force=(current.schedule_expr, current.schedule_timezone, current.active)
                != (r.schedule_expr, r.schedule_timezone, r.active),
            )
            r = db.get_job(r.id)
    except Exception as e:
        logger.debug(f"Watchlists: schedule sync skipped: {e}")
    output_prefs = _normalize_output_prefs(getattr(r, "output_prefs_json", None))
    ingest_prefs = output_prefs.get("ingest") if isinstance(output_prefs, dict) else None
    return Job(
        id=r.id,
        name=r.name,
        description=r.description,
        watchlist_id=getattr(r, "watchlist_id", None),
        scope=(json.loads(r.scope_json or "{}")),
        schedule_expr=r.schedule_expr,
        timezone=r.schedule_timezone,
        active=bool(r.active),
        max_concurrency=r.max_concurrency,
        per_host_delay_ms=r.per_host_delay_ms,
        retry_policy=(json.loads(r.retry_policy_json or "{}")),
        output_prefs=output_prefs,
        ingest_prefs=ingest_prefs,
        job_filters=_normalize_filters_payload(getattr(r, "job_filters_json", None)),
        created_at=r.created_at,
        updated_at=r.updated_at,
        last_run_at=r.last_run_at,
        next_run_at=r.next_run_at,
    )


@router.get("/jobs/{job_id}/clusters", summary="List claim clusters subscribed to a monitor job")
async def list_job_clusters(
    job_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    rows = db.list_watchlist_clusters(job_id)
    return {"job_id": int(job_id), "watchlist_id": int(job_id), "clusters": rows}


@router.post("/jobs/{job_id}/clusters", summary="Subscribe monitor job to a claim cluster")
async def add_job_cluster(
    job_id: int = Path(..., ge=1),
    cluster_id: int = Body(..., embed=True, ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    db.add_watchlist_cluster(job_id, cluster_id)
    return {
        "status": "added",
        "job_id": int(job_id),
        "watchlist_id": int(job_id),
        "cluster_id": int(cluster_id),
    }


@router.delete("/jobs/{job_id}/clusters/{cluster_id}", summary="Unsubscribe monitor job from a claim cluster")
async def remove_job_cluster(
    job_id: int = Path(..., ge=1),
    cluster_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    removed = db.remove_watchlist_cluster(job_id, cluster_id)
    if not removed:
        raise HTTPException(status_code=404, detail="cluster_subscription_not_found")
    return {
        "status": "removed",
        "job_id": int(job_id),
        "watchlist_id": int(job_id),
        "cluster_id": int(cluster_id),
    }


@router.get("/{watchlist_id}/clusters", summary="List claim clusters for a watchlist (legacy alias for /jobs/{job_id}/clusters)")
async def list_watchlist_clusters(
    watchlist_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        db.get_job(watchlist_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    rows = db.list_watchlist_clusters(watchlist_id)
    return {"watchlist_id": int(watchlist_id), "clusters": rows}


@router.post("/{watchlist_id}/clusters", summary="Subscribe watchlist to a claim cluster")
async def add_watchlist_cluster(
    watchlist_id: int = Path(..., ge=1),
    cluster_id: int = Body(..., embed=True, ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        db.get_job(watchlist_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    db.add_watchlist_cluster(watchlist_id, cluster_id)
    return {"status": "added", "watchlist_id": int(watchlist_id), "cluster_id": int(cluster_id)}


@router.delete("/{watchlist_id}/clusters/{cluster_id}", summary="Unsubscribe watchlist from a claim cluster")
async def remove_watchlist_cluster(
    watchlist_id: int = Path(..., ge=1),
    cluster_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        db.get_job(watchlist_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    removed = db.remove_watchlist_cluster(watchlist_id, cluster_id)
    if not removed:
        raise HTTPException(status_code=404, detail="cluster_subscription_not_found")
    return {"status": "removed", "watchlist_id": int(watchlist_id), "cluster_id": int(cluster_id)}


@router.delete(
    "/jobs/{job_id}",
    response_model=JobDeleteResponse,
    summary="Delete job with reversible window",
)
async def delete_job(
    job_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    from tldw_Server_API.app.services.workflows_scheduler import (
        bind_linked_watchlist_schedule,
        retry_watchlist_schedule_retirements,
    )

    try:
        r = db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    try:
        retire_schedule = bind_linked_watchlist_schedule(r)
    except (_DatabaseError, *_WATCHLISTS_NONCRITICAL_EXCEPTIONS) as exc:
        raise HTTPException(status_code=503, detail="job_schedule_cleanup_pending") from exc
    try:
        ok, restore_expires_at = db.delete_job_reversible(
            job_id,
            undo_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
            expected_job=r,
            retire_schedule=retire_schedule,
        )
    except WatchlistJobIdentityConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WatchlistJobChangedError:
        raise HTTPException(status_code=409, detail="job_schedule_changed") from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not ok or not restore_expires_at:
        raise HTTPException(status_code=404, detail="job_not_found")
    retry_watchlist_schedule_retirements(db, r)
    return JobDeleteResponse(
        success=True,
        job_id=int(job_id),
        restore_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
        restore_expires_at=restore_expires_at,
    )


@router.post("/jobs/{job_id}/restore", response_model=Job, summary="Restore recently deleted job")
async def restore_job(
    job_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        row = await run_in_threadpool(db.restore_job, job_id)
    except WatchlistJobIdentityConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc) or "job_restore_conflict") from exc
    except WatchlistJobChangedError:
        raise HTTPException(status_code=409, detail="job_restore_conflict") from None
    except KeyError as exc:
        code = str(exc.args[0]) if exc.args else "job_restore_not_found"
        if code == "job_restore_expired":
            raise HTTPException(status_code=410, detail=code) from None
        raise HTTPException(status_code=404, detail=code) from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc) or "job_restore_conflict") from exc

    return await run_in_threadpool(_register_restored_job, db, row, current_user)


def _register_restored_job(db: WatchlistsDatabase, row: Any, current_user: User) -> Job:
    """Recompute and register the restored schedule on a worker thread."""
    try:
        next_run = _compute_next_run(row.schedule_expr, row.schedule_timezone)
        db.set_job_history(row.id, next_run_at=next_run, expected_job=row)
    except (_DatabaseError, *_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
        logger.warning("Watchlists: could not update schedule history for restored job {}", row.id)

    try:
        if row.schedule_expr:
            from tldw_Server_API.app.services.workflows_scheduler import register_watchlist_schedule

            register_watchlist_schedule(
                db, row,
                tenant_id=str(getattr(current_user, "tenant_id", "default")),
                timezone=_normalize_tz(row.schedule_timezone) or "UTC",
            )
            row = db.get_job(row.id)
    except Exception:
        logger.warning("Watchlists: could not attach schedule for restored job {}", row.id)

    output_prefs = _normalize_output_prefs(getattr(row, "output_prefs_json", None))
    ingest_prefs = output_prefs.get("ingest") if isinstance(output_prefs, dict) else None
    return Job(
        id=row.id,
        name=row.name,
        description=row.description,
        watchlist_id=getattr(row, "watchlist_id", None),
        scope=(json.loads(row.scope_json or "{}")),
        schedule_expr=row.schedule_expr,
        timezone=row.schedule_timezone,
        active=bool(row.active),
        max_concurrency=row.max_concurrency,
        per_host_delay_ms=row.per_host_delay_ms,
        retry_policy=(json.loads(row.retry_policy_json or "{}")),
        output_prefs=output_prefs,
        ingest_prefs=ingest_prefs,
        job_filters=_normalize_filters_payload(getattr(row, "job_filters_json", None)),
        created_at=row.created_at,
        updated_at=row.updated_at,
        last_run_at=row.last_run_at,
        next_run_at=row.next_run_at,
    )


@router.patch("/jobs/{job_id}/filters", response_model=WatchlistFiltersPayload, summary="Replace job filters")
async def replace_job_filters(
    request: Request,
    job_id: int = Path(..., ge=1),
    payload: WatchlistFiltersPayload = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    response: Response = None,  # type: ignore[assignment]
):
    try:
        db.get_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    updated = db.set_job_filters(job_id, payload.model_dump())
    # Normalize and return
    try:
        parsed = (
            json.loads(updated.job_filters_json or "{}")
            if getattr(updated, "job_filters_json", None)
            else {"filters": []}
        )
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        parsed = {"filters": []}
    return WatchlistFiltersPayload(**parsed) if isinstance(parsed, dict) else WatchlistFiltersPayload(filters=[])


@router.post("/jobs/{job_id}/filters:add", response_model=WatchlistFiltersPayload, summary="Append job filters")
async def append_job_filters(
    request: Request,
    job_id: int = Path(..., ge=1),
    payload: WatchlistFiltersPayload = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    response: Response = None,  # type: ignore[assignment]
):
    try:
        updated = await run_in_threadpool(db.append_job_filters, job_id, payload.model_dump()["filters"])
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    return WatchlistFiltersPayload(**updated)


@router.post(
    "/jobs/{job_id}/run",
    response_model=Run,
    summary="Trigger a run (executes pipeline)",
    dependencies=[Depends(rbac_rate_limit("watchlists.run"))],
)
async def trigger_run(
    job_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        # Ensure job exists before execution
        await run_in_threadpool(db.get_job, job_id)
        await _reader_request(watchlist_upgrade.require_reviewed, db)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None

    try:
        result = await _pipeline.run_watchlist_job(
            int(current_user.id),
            job_id,
            tenant_id=_resolve_request_tenant_id(current_user),
            companion_route=f"/api/v1/watchlists/jobs/{job_id}/run",
        )
        run_id = int(result.get("run_id"))
        run = await run_in_threadpool(db.get_run, run_id)
    except ReaderConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError:
        raise HTTPException(status_code=500, detail="run_lookup_failed") from None
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as e:
        logger.error(f"trigger_run failed: {e}")
        raise HTTPException(status_code=500, detail="run_trigger_failed") from e
    stats_dict: dict[str, Any] | None = None
    try:
        stats_dict = json.loads(run.stats_json or "{}") if run.stats_json else None
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        stats_dict = None
    return Run(
        id=run.id,
        job_id=run.job_id,
        status=run.status,
        started_at=run.started_at,
        finished_at=run.finished_at,
        stats=stats_dict,
        error_msg=run.error_msg,
    )


@router.get("/jobs/{job_id}/runs", response_model=RunsListResponse, summary="List runs for a job")
async def list_runs_for_job(
    job_id: int = Path(..., ge=1),
    status: str | None = Query(
        None,
        description="Exact run status or comma-separated statuses, e.g. failed,partial",
    ),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: list runs for another user ID.",
    ),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _enforce_runs_admin_if_configured(current_user)
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    limit = size
    offset = (page - 1) * limit
    rows, total = target_db.list_runs_for_job(job_id, limit=limit, offset=offset, status=status)
    items = [
        Run(
            id=r.id,
            job_id=r.job_id,
            status=r.status,
            started_at=r.started_at,
            finished_at=r.finished_at,
            stats=(json.loads(r.stats_json or "{}") if r.stats_json else None),
            error_msg=r.error_msg,
        )
        for r in rows
    ]
    has_more = (offset + len(items)) < int(total or 0)
    return RunsListResponse(
        items=items,
        total=total,
        has_more=has_more,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
            has_more=has_more,
        ),
    )


@router.get("/runs", response_model=RunsListResponse, summary="List runs across all jobs")
async def list_runs_global(
    q: str | None = Query(None, description="Filter by job name/description, run status, or run id (text)"),
    status: str | None = Query(
        None,
        description="Exact run status or comma-separated statuses, e.g. failed,partial",
    ),
    watchlist_id: int | None = Query(None, ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: list runs for another user ID.",
    ),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _enforce_runs_admin_if_configured(current_user)
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    limit = size
    offset = (page - 1) * limit
    _ensure_watchlist_exists(target_db, watchlist_id)
    rows, total = target_db.list_runs(
        q=q,
        limit=limit,
        offset=offset,
        watchlist_id=watchlist_id,
        status=status,
    )
    items = [
        Run(
            id=r.id,
            job_id=r.job_id,
            status=r.status,
            started_at=r.started_at,
            finished_at=r.finished_at,
            stats=(json.loads(r.stats_json or "{}") if r.stats_json else None),
            error_msg=r.error_msg,
        )
        for r in rows
    ]
    has_more = (offset + len(items)) < int(total or 0)
    return RunsListResponse(
        items=items,
        total=total,
        has_more=has_more,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
            has_more=has_more,
        ),
    )


@router.get(
    "/runs/export.csv",
    response_class=PlainTextResponse,
    responses={
        200: {
            "description": "Watchlist runs exported as CSV.",
            "content": {
                "text/csv; charset=utf-8": {},
            },
        },
    },
    summary="Export runs as CSV (global or by job)",
)
async def export_runs_csv(
    scope: str = Query("global", pattern="^(global|job)$"),
    job_id: int | None = Query(None, ge=1),
    watchlist_id: int | None = Query(None, ge=1),
    status: str | None = Query(
        None,
        description="Exact run status or comma-separated statuses, e.g. failed,partial",
    ),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: export runs for another user ID.",
    ),
    q: str | None = Query(None),
    page: int = Query(1, ge=1),
    size: int = Query(200, ge=1, le=1000),
    include_tallies: bool = Query(False, description="When true, include a filter_tallies_json column per row"),
    tallies_mode: Literal["per_run", "aggregate"] = Query(
        "per_run",
        description="Tallies export mode when include_tallies=true. Use 'aggregate' to export global filter-key totals.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _enforce_runs_admin_if_configured(current_user)
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    _ensure_watchlist_exists(target_db, watchlist_id)
    """Return a CSV export of runs with basic counters.

    Columns: id,job_id,status,started_at,finished_at,items_found,items_ingested,filters_include,filters_exclude,filters_flag
    """
    limit = size
    offset = (page - 1) * limit

    def _safe_parse_stats(raw_stats_json: str | None) -> dict[str, Any]:
        try:
            parsed = json.loads(raw_stats_json or "{}") if raw_stats_json else {}
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            parsed = {}
        if not isinstance(parsed, dict):
            return {}
        return parsed

    def _safe_parse_filter_tallies(stats: dict[str, Any]) -> dict[str, int]:
        raw_tallies = stats.get("filter_tallies")
        if not isinstance(raw_tallies, dict):
            return {}
        tallies_out: dict[str, int] = {}
        for key, value in raw_tallies.items():
            key_text = str(key).strip()
            if not key_text:
                continue
            if isinstance(value, (int, float)):
                tallies_out[key_text] = int(value)
        return tallies_out

    if include_tallies and tallies_mode == "aggregate":
        if scope != "global":
            raise HTTPException(status_code=400, detail="tallies_aggregation_global_only")

        aggregate: dict[str, int] = {}
        scan_offset = 0
        scan_limit = 1000
        while True:
            scan_rows, _scan_total = target_db.list_runs(
                q=q,
                limit=scan_limit,
                offset=scan_offset,
                watchlist_id=watchlist_id,
                status=status,
            )
            if not scan_rows:
                break
            for row in scan_rows:
                stats = _safe_parse_stats(row.stats_json)
                tallies = _safe_parse_filter_tallies(stats)
                for tally_key, tally_count in tallies.items():
                    aggregate[tally_key] = aggregate.get(tally_key, 0) + tally_count
            if len(scan_rows) < scan_limit:
                break
            scan_offset += len(scan_rows)

        output = io.StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["filter_key", "count"])
        for key, count in sorted(aggregate.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow([key, int(count)])
        filename = f"watchlists_runs_global_tallies_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.csv"
        return PlainTextResponse(
            output.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f"attachment; filename={filename}",
                "X-Has-More": "false",
            },
        )

    if scope == "job":
        if not job_id:
            raise HTTPException(status_code=400, detail="job_id_required")
        rows, total = target_db.list_runs_for_job(
            job_id,
            limit=limit,
            offset=offset,
            watchlist_id=watchlist_id,
            status=status,
        )
    else:
        rows, total = target_db.list_runs(
            q=q,
            limit=limit,
            offset=offset,
            watchlist_id=watchlist_id,
            status=status,
        )
    headers = [
        "id",
        "job_id",
        "status",
        "started_at",
        "finished_at",
        "items_found",
        "items_ingested",
        "filters_include",
        "filters_exclude",
        "filters_flag",
    ]
    if include_tallies:
        headers.append("filter_tallies_json")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(headers)
    for r in rows:
        stats = _safe_parse_stats(r.stats_json)
        vals = [
            int(r.id),
            int(r.job_id),
            r.status or "",
            r.started_at or "",
            r.finished_at or "",
            int((stats or {}).get("items_found", 0) or 0),
            int((stats or {}).get("items_ingested", 0) or 0),
            int(((stats.get("filters_actions") or {}).get("include", 0)) if isinstance(stats, dict) else 0),
            int(((stats.get("filters_actions") or {}).get("exclude", 0)) if isinstance(stats, dict) else 0),
            int(((stats.get("filters_actions") or {}).get("flag", 0)) if isinstance(stats, dict) else 0),
        ]
        if include_tallies:
            try:
                vals.append(json.dumps(_safe_parse_filter_tallies(stats)))
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                vals.append("{}")
        writer.writerow(vals)
    filename = f"watchlists_runs_{scope}_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.csv"
    # Include lightweight pagination metadata parity via header
    try:
        has_more = (offset + len(rows)) < int(total or 0)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        has_more = False
    return PlainTextResponse(
        output.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename={filename}",
            "X-Has-More": "true" if has_more else "false",
        },
    )


@router.get("/runs/{run_id}", response_model=Run, summary="Get a run")
async def get_run(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: fetch a run from another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _enforce_runs_admin_if_configured(current_user)
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    try:
        r = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    return Run(
        id=r.id,
        job_id=r.job_id,
        status=r.status,
        started_at=r.started_at,
        finished_at=r.finished_at,
        stats=(json.loads(r.stats_json or "{}") if r.stats_json else None),
        error_msg=r.error_msg,
    )


@router.post("/runs/{run_id}/cancel", response_model=RunCancelResponse, summary="Cancel a run")
async def cancel_run(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: cancel a run for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _enforce_runs_admin_if_configured(current_user)
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    try:
        run = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None

    status_now = str(run.status or "").strip().lower()
    terminal_statuses = {"completed", "succeeded", "partial", "failed", "cancelled"}
    cancellable_statuses = {"queued", "pending", "running"}

    if status_now == "cancelled":
        return RunCancelResponse(
            run_id=int(run.id),
            status="cancelled",
            cancelled=True,
            message="already_cancelled",
        )

    if status_now in terminal_statuses and status_now != "cancelled":
        return RunCancelResponse(
            run_id=int(run.id),
            status=str(run.status),
            cancelled=False,
            message="run_not_cancellable",
        )

    if status_now not in cancellable_statuses:
        return RunCancelResponse(
            run_id=int(run.id),
            status=str(run.status),
            cancelled=False,
            message="run_not_cancellable",
        )

    updated = target_db.update_run(
        run_id,
        status="cancelled",
        finished_at=_utcnow_iso(),
        error_msg=(run.error_msg or "cancelled_by_user"),
    )
    return RunCancelResponse(
        run_id=int(updated.id),
        status=str(updated.status),
        cancelled=True,
        message="cancel_requested",
    )


def _build_run_detail_stats(
    stats: dict[str, Any],
    *,
    items_found: int,
    items_ingested: int,
) -> dict[str, Any]:
    """Build run-detail stats without dropping legacy flat filter counters."""
    detail_stats: dict[str, Any] = {
        key: value
        for key, value in stats.items()
        if key != "filter_tallies"
    }
    detail_stats.update({
        "items_found": items_found,
        "items_ingested": items_ingested,
    })
    for key in ("filters_include", "filters_exclude", "filters_flag"):
        detail_stats[key] = _coerce_run_detail_filter_count(detail_stats.get(key)) or 0
    try:
        if isinstance(stats.get("filters_matched"), int):
            detail_stats["filters_matched"] = int(stats.get("filters_matched") or 0)
        fa = stats.get("filters_actions")
        if isinstance(fa, dict):
            for k in ("include", "exclude", "flag"):
                count = _coerce_run_detail_filter_count(fa.get(k))
                if count is not None:
                    detail_stats[f"filters_{k}"] = count
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        pass
    return detail_stats


def _coerce_run_detail_filter_count(value: Any) -> int | None:
    """Coerce JSON numeric filter counters while rejecting booleans and invalid values."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


@router.get("/runs/{run_id}/details", response_model=RunDetail, summary="Get run details with stats and logs")
async def get_run_details(
    run_id: int = Path(..., ge=1),
    include_tallies: bool = Query(False, description="When true, include filter_tallies in the response"),
    filtered_sample_max: int = Query(
        5, ge=0, le=50, description="Optional number of filtered items to include as a sample"
    ),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: fetch run details for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    response: Response = None,  # type: ignore[assignment]
):
    _enforce_runs_admin_if_configured(current_user)
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    """Return a summarized view of run stats and logs.

    Note: Per-filter tallies are retained in the raw run stats (GET /watchlists/runs/{run_id})
    under the key `filter_tallies` for detailed analysis. This detail view returns
    flattened totals (filters_include/exclude/flag) for quick inspection.
    """
    try:
        r = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    # Stats defaulting
    stats = {}
    try:
        stats = json.loads(r.stats_json or "{}") if r.stats_json else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        stats = {}
    if not isinstance(stats, dict):
        stats = {}
    items_found = int(stats.get("items_found", 0) or 0)
    items_ingested = int(stats.get("items_ingested", 0) or 0)
    # Log content (best-effort; truncated)
    log_text = None
    truncated = False
    if r.log_path:
        try:
            p = _resolve_watchlist_log_path(user_id=int(resolved_user_id), log_path=r.log_path)
            if p and p.exists():
                content = await run_in_threadpool(p.read_text, encoding="utf-8", errors="replace")
                max_len = 65536
                if len(content) > max_len:
                    log_text = content[-max_len:]
                    truncated = True
                else:
                    log_text = content
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            log_text = None
            truncated = False
    # Build stats for detail view, preserving raw stats while keeping opt-in tallies gated.
    detail_stats = _build_run_detail_stats(
        stats,
        items_found=items_found,
        items_ingested=items_ingested,
    )
    # Optional tallies
    tallies_out = None
    if include_tallies:
        try:
            tallies = stats.get("filter_tallies")
            if isinstance(tallies, dict):
                # Coerce values to int
                tallies_out = {
                    str(k): int(v)
                    for k, v in tallies.items()
                    if isinstance(k, (str, int)) and isinstance(v, (int, float))
                }
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            tallies_out = None

    # Optional filtered items sample for triage
    filtered_sample = None
    if filtered_sample_max and filtered_sample_max > 0:
        try:
            rows, _ = target_db.list_items(run_id=run_id, status="filtered", limit=int(filtered_sample_max), offset=0)
            filtered_sample = [
                {
                    "id": it.id,
                    "title": it.title,
                    "url": it.url,
                    "status": it.status,
                }
                for it in rows
            ]
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            filtered_sample = None

    # Expose filter debug max knob via header for visibility
    try:
        debug_max_env = int(os.getenv("WATCHLISTS_FILTER_DEBUG_MAX", "100") or 100)
        if response is not None:
            response.headers["X-Watchlists-Filter-Debug-Max"] = str(debug_max_env)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        pass

    return RunDetail(
        id=r.id,
        job_id=r.job_id,
        status=r.status,
        started_at=r.started_at,
        finished_at=r.finished_at,
        stats=detail_stats,
        filter_tallies=tallies_out,
        error_msg=r.error_msg,
        log_text=log_text,
        log_path=r.log_path,
        truncated=truncated,
        filtered_sample=filtered_sample,
    )


# --------------------
# WebSocket run stream
# --------------------


@router.websocket("/runs/{run_id}/stream")
async def stream_run(websocket: WebSocket, run_id: int):
    """Stream a run's status, stats and log to its owner.

    Authentication (read scope for API keys): ``Authorization: Bearer``, ``X-API-KEY``, the
    ``bearer, <token or key>`` subprotocol, or the single-user cookie. Deprecated, for the
    shipped watchlists-stream client: ``?token=`` / ``?api_key=`` (TASK-13950.7).
    """
    try:
        principal = await resolve_ws_principal_or_deprecated_query(websocket, required_scope="read")
        if principal.user_id is None:  # a service token owns no run
            raise WebSocketException(code=WS_UNAUTHENTICATED, reason="user_principal_required")
    except WebSocketException as exc:
        try:
            await websocket.close(code=exc.code)
        finally:
            return  # noqa: B012
    user_id = int(principal.user_id)
    db = WatchlistsDatabase.for_user(user_id)
    try:
        run = db.get_run(int(run_id))
    except KeyError:
        try:
            await websocket.close(code=4404)
        finally:
            return  # noqa: B012

    await websocket.accept(subprotocol=auth_subprotocol(websocket))
    stream = WebSocketStream(
        websocket,
        heartbeat_interval_s=0.0,
        idle_timeout_s=None,
        close_on_done=False,
        labels={"component": "watchlists", "endpoint": "watchlists_run_ws"},
    )
    await stream.start()

    log_tail_max = int(os.getenv("WATCHLISTS_WS_LOG_TAIL_MAX", "65536") or 65536)
    log_chunk_max = int(os.getenv("WATCHLISTS_WS_LOG_CHUNK_MAX", "8192") or 8192)
    poll_interval = float(os.getenv("WATCHLISTS_WS_POLL_INTERVAL", "1.0") or 1.0)
    if poll_interval < 0.2:
        poll_interval = 0.2

    def _parse_stats(raw: str | None) -> dict[str, Any]:
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            return {}

    last_status = run.status
    last_stats_raw = run.stats_json
    last_error = run.error_msg
    log_text, log_offset, log_inode, log_truncated = await run_in_threadpool(
        _read_log_tail,
        log_path=run.log_path,
        user_id=user_id,
        max_bytes=log_tail_max,
    )
    await stream.send_json(
        {
            "type": "snapshot",
            "run": {
                "id": run.id,
                "job_id": run.job_id,
                "status": run.status,
                "started_at": run.started_at,
                "finished_at": run.finished_at,
            },
            "stats": _parse_stats(run.stats_json),
            "error_msg": run.error_msg,
            "log_tail": log_text,
            "log_truncated": log_truncated,
        }
    )

    try:
        while True:
            run = db.get_run(int(run_id))
            stats_raw = run.stats_json
            if run.status != last_status or stats_raw != last_stats_raw or run.error_msg != last_error:
                await stream.send_json(
                    {
                        "type": "run_update",
                        "run": {
                            "id": run.id,
                            "job_id": run.job_id,
                            "status": run.status,
                            "started_at": run.started_at,
                            "finished_at": run.finished_at,
                        },
                        "stats": _parse_stats(stats_raw),
                        "error_msg": run.error_msg,
                    }
                )
                last_status = run.status
                last_stats_raw = stats_raw
                last_error = run.error_msg

            chunk, log_offset, log_inode = await run_in_threadpool(
                _read_log_chunk,
                log_path=run.log_path,
                user_id=user_id,
                offset=log_offset,
                max_bytes=log_chunk_max,
                inode=log_inode,
            )
            if chunk:
                await stream.send_json({"type": "log", "text": chunk})
            elif (run.status or "").strip().lower() not in {"running", "queued", "pending"}:
                await stream.send_json({"type": "complete", "status": run.status})
                break
            else:
                await stream.send_json({"type": "heartbeat", "ts": datetime.utcnow().isoformat()})

            await asyncio.sleep(poll_interval)
    except WebSocketDisconnect:
        logger.info("Watchlists WS disconnected")
        raise
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"Watchlists WS error: {exc}")
        with contextlib.suppress(_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
            await stream.ws.close(code=status.WS_1011_INTERNAL_ERROR)


# --------------------
# Operator Recovery
# --------------------


def _parse_json_object(raw: Any) -> dict[str, Any]:
    """Parse a JSON object payload without leaking malformed metadata errors."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


_TEXT_DELIVERY_FORMATS = {"html", "md", "markdown", "txt", "text"}
_AUDIO_DELIVERY_FORMATS = {"aac", "flac", "m4a", "mp3", "ogg", "opus", "wav"}
_AUDIO_DELIVERY_TYPES = {"audio", "audio_briefing", "podcast_audio", "tts_audio"}


def _sanitize_delivery_result(raw: Any) -> dict[str, Any]:
    """Return delivery status fields safe for output metadata and diagnostics."""
    if not isinstance(raw, dict):
        return {}
    channel = str(raw.get("channel") or "").strip()
    delivery_status = str(raw.get("status") or "").strip()
    safe: dict[str, Any] = {}
    if channel:
        safe["channel"] = channel
    if delivery_status:
        safe["status"] = delivery_status

    reason = raw.get("reason")
    if isinstance(reason, str) and reason:
        safe["reason"] = reason[:120]

    document_id = raw.get("document_id")
    if document_id is not None:
        safe["document_id"] = document_id

    deliveries = raw.get("deliveries")
    if isinstance(deliveries, list):
        status_counts: dict[str, int] = {}
        for entry in deliveries:
            if not isinstance(entry, dict):
                continue
            entry_status = str(entry.get("status") or "unknown")
            status_counts[entry_status] = status_counts.get(entry_status, 0) + 1
        safe["delivery_count"] = len(deliveries)
        if status_counts:
            safe["delivery_status_counts"] = status_counts
    return safe


def _sanitize_delivery_results(raw: Any) -> list[dict[str, Any]]:
    """Sanitize delivery result lists from current and historical metadata."""
    if not isinstance(raw, list):
        return []
    return [safe for entry in raw if (safe := _sanitize_delivery_result(entry))]


def _notification_delivery_summary(result: Any) -> dict[str, Any]:
    """Convert a NotificationResult-like object into a sanitized result summary."""
    details = getattr(result, "details", None)
    raw = dict(details) if isinstance(details, dict) else {}
    raw["channel"] = getattr(result, "channel", raw.get("channel", ""))
    raw["status"] = getattr(result, "status", raw.get("status", ""))
    return _sanitize_delivery_result(raw)


def _is_audio_output_row(row: Any, metadata: dict[str, Any]) -> bool:
    """Return whether an output row is an audio artifact or audio-derived variant."""
    output_format = str(getattr(row, "format", None) or metadata.get("format") or "").lower()
    output_type = str(getattr(row, "type", None) or metadata.get("type") or "").lower()
    variant_kind = str(metadata.get("variant_kind") or "").lower()
    return (
        output_format in _AUDIO_DELIVERY_FORMATS
        or output_type in _AUDIO_DELIVERY_TYPES
        or variant_kind in {"audio", "tts"}
    )


def _external_delivery_plan(raw: Any) -> dict[str, dict[str, Any]]:
    """Return only enabled email and Chatbook adapters from a delivery plan."""
    if not isinstance(raw, dict):
        return {}
    external: dict[str, dict[str, Any]] = {}
    for channel in ("email", "chatbook"):
        config = raw.get(channel)
        if isinstance(config, dict) and config and config.get("enabled", True) is True:
            external[channel] = dict(config)
    return external


def _has_delivery_plan(metadata: dict[str, Any]) -> bool:
    """Return whether metadata includes an enabled external delivery plan."""
    return bool(_external_delivery_plan(metadata.get("delivery_plan")))


def _is_canonical_delivery_output(row: Any, metadata: dict[str, Any]) -> bool:
    """Prefer the base text artifact for delivery retries over derived outputs."""
    if not _has_delivery_plan(metadata) or _is_audio_output_row(row, metadata):
        return False
    if metadata.get("variant_of") is not None or metadata.get("variant_kind"):
        return False
    output_format = str(getattr(row, "format", None) or metadata.get("format") or "").lower()
    return not output_format or output_format in _TEXT_DELIVERY_FORMATS


def _output_row_summary(row: Any) -> dict[str, Any]:
    """Build the diagnostics-safe subset of an output artifact row."""
    metadata = _parse_output_metadata(row)
    return {
        "id": int(getattr(row, "id", 0) or 0),
        "run_id": getattr(row, "run_id", None),
        "job_id": getattr(row, "job_id", None),
        "title": getattr(row, "title", None),
        "format": getattr(row, "format", None),
        "type": getattr(row, "type", None),
        "created_at": getattr(row, "created_at", None),
        "deliveries": _sanitize_delivery_results(metadata.get("deliveries")),
        "delivery_plan_present": _has_delivery_plan(metadata),
        "audio_briefing_status": metadata.get("audio_briefing_status"),
        "audio_briefing_task_id": metadata.get("audio_briefing_task_id"),
        "audio_briefing_reason": metadata.get("audio_briefing_reason"),
    }


async def _list_run_watchlist_outputs(collections_db: Any, run_id: int, *, limit: int = 10) -> list[Any]:
    """List watchlist-origin output artifacts for a run without blocking the event loop."""
    rows, _total = await run_in_threadpool(
        collections_db.list_output_artifacts,
        run_id=run_id,
        limit=limit,
        offset=0,
        metadata_origin="watchlists",
    )
    return list(rows or [])


def _retry_audio_projection(run_id: int, audio_result: Any, status: str) -> dict[str, Any]:
    """Build the active empty audio graph used immediately after a queued retry."""
    return {
        "run_id": run_id,
        "task_id": str(audio_result.task_id) if audio_result.task_id else None,
        "status": status,
        "audio_request_id": audio_result.audio_request_id,
        "script_artifact": None,
        "speaker_artifacts": [],
        "final_artifact": None,
        "artifact_id": None,
        "download_url": None,
        "size_bytes": None,
        "mime_type": None,
        "stale": False,
    }


async def _build_briefing_projection(
    *,
    occurrence: Any,
    current_user: User,
    resolved_user_id: int,
    watchlists_db: Any,
    collections_db: Any,
) -> WatchlistBriefingProjection:
    """Load current audio state and validate the core occurrence projection."""
    contract = _parse_json_object(getattr(occurrence, "contract_json", None))
    audio: dict[str, Any] | None = None
    if bool(contract.get("audio", {}).get("enabled")):
        try:
            audio = await get_run_audio(
                run_id=int(occurrence.run_id),
                target_user_id=resolved_user_id
                if resolved_user_id != _safe_int(getattr(current_user, "id", None), -1)
                else None,
                current_user=current_user,
                db=watchlists_db,
                collections_db=collections_db,
            )
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
    try:
        projection = build_briefing_projection(
            occurrence=occurrence,
            watchlists_db=watchlists_db,
            collections_db=collections_db,
            audio=audio,
        )
    except InvalidStoragePathError as exc:
        raise HTTPException(status_code=400, detail="invalid_path") from exc
    except StorageUnavailableError as exc:
        raise HTTPException(status_code=500, detail="storage_unavailable") from exc
    return WatchlistBriefingProjection.model_validate(projection)


async def _owned_briefing_context(
    *,
    run_id: int,
    target_user_id: int | None,
    current_user: User,
    db: Any,
    collections_db: Any,
) -> tuple[int, Any, Any, Any]:
    _enforce_runs_admin_if_configured(current_user)
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    target_collections_db = _resolve_collections_db_for_target_user(
        current_user=current_user,
        current_db=collections_db,
        target_user_id=resolved_user_id,
    )
    try:
        target_db.get_run(run_id)
        occurrence = target_db.get_briefing_occurrence_for_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="briefing_not_found") from None
    return resolved_user_id, target_db, target_collections_db, occurrence


def _run_briefing_occurrence_or_none(db: Any, run_id: int) -> Any | None:
    """Return a real exact-run occurrence while preserving legacy/mock DB compatibility."""
    lookup = getattr(db, "get_briefing_occurrence_for_run", None)
    if not callable(lookup):
        return None
    try:
        occurrence = lookup(run_id)
    except (AttributeError, KeyError):
        return None
    return occurrence if _safe_int(getattr(occurrence, "run_id", None), -1) == run_id else None


@router.get(
    "/briefings/latest",
    response_model=WatchlistBriefingProjection,
    summary="Get the latest briefing fulfillment projection",
    dependencies=[Depends(rbac_rate_limit("watchlists.read"))],
)
async def get_latest_watchlist_briefing(
    watchlist_id: int | None = Query(None, ge=1),
    target_user_id: int | None = Query(None, ge=1),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_watchlists_db_for_user),
    collections_db: Any = Depends(get_collections_db_for_user),
) -> WatchlistBriefingProjection:
    """Return the latest owned occurrence, optionally scoped to one Watchlist."""
    _enforce_runs_admin_if_configured(current_user)
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    target_collections_db = _resolve_collections_db_for_target_user(
        current_user=current_user,
        current_db=collections_db,
        target_user_id=resolved_user_id,
    )
    _ensure_watchlist_exists(target_db, watchlist_id)
    try:
        occurrence = target_db.get_latest_briefing_occurrence_for_watchlist(watchlist_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="briefing_not_found") from None
    return await _build_briefing_projection(
        occurrence=occurrence,
        current_user=current_user,
        resolved_user_id=resolved_user_id,
        watchlists_db=target_db,
        collections_db=target_collections_db,
    )


@router.get(
    "/runs/{run_id}/briefing",
    response_model=WatchlistBriefingProjection,
    summary="Get briefing fulfillment for an exact run",
    dependencies=[Depends(rbac_rate_limit("watchlists.read"))],
)
async def get_watchlist_run_briefing(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(None, ge=1),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_watchlists_db_for_user),
    collections_db: Any = Depends(get_collections_db_for_user),
) -> WatchlistBriefingProjection:
    """Return one exact owned occurrence even when a newer job run exists."""
    resolved_user_id, target_db, target_collections_db, occurrence = await _owned_briefing_context(
        run_id=run_id,
        target_user_id=target_user_id,
        current_user=current_user,
        db=db,
        collections_db=collections_db,
    )
    return await _build_briefing_projection(
        occurrence=occurrence,
        current_user=current_user,
        resolved_user_id=resolved_user_id,
        watchlists_db=target_db,
        collections_db=target_collections_db,
    )


@router.post(
    "/runs/{run_id}/briefing/retry",
    response_model=WatchlistBriefingProjection,
    summary="Retry one briefing fulfillment stage",
    dependencies=[Depends(rbac_rate_limit("watchlists.run"))],
)
async def retry_watchlist_briefing_stage(
    payload: WatchlistBriefingRetryRequest,
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(None, ge=1),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_watchlists_db_for_user),
    collections_db: Any = Depends(get_collections_db_for_user),
) -> WatchlistBriefingProjection:
    """Retry only the selected owned stage, preserving already-ready artifacts."""
    resolved_user_id, target_db, target_collections_db, occurrence = await _owned_briefing_context(
        run_id=run_id,
        target_user_id=target_user_id,
        current_user=current_user,
        db=db,
        collections_db=collections_db,
    )
    tenant_id = await _resolve_watchlist_workflow_tenant_id(
        current_user=current_user,
        resolved_user_id=resolved_user_id,
    )
    raw_stages = _parse_json_object(occurrence.stages_json)
    current_stage = raw_stages.get(payload.stage)
    if not isinstance(current_stage, dict):
        current_stage = {"status": "not_started"}
    if current_stage.get("status") == "ready" and not payload.regenerate:
        raise HTTPException(status_code=409, detail="stage_already_ready")

    if payload.stage.startswith("deliver:"):
        adapter = payload.stage.partition(":")[2]
        contract = _parse_json_object(occurrence.contract_json)
        if adapter not in external_delivery_adapters(contract):
            raise HTTPException(status_code=422, detail="delivery_adapter_not_configured")
        if reconcile_successful_delivery_attempt(
            watchlists_db=target_db,
            occurrence=occurrence,
            adapter=adapter,
        ) is not None:
            raise HTTPException(status_code=409, detail="stage_already_ready")
        outcome = current_stage.get("outcome")
        if outcome == "successful":
            raise HTTPException(status_code=409, detail="stage_already_ready")
        if outcome in {"unknown", "sending"} and not payload.confirm_unknown_delivery_retry:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "unknown_delivery_confirmation_required",
                    "message": "Delivery outcome is unknown. Review the destination and confirm retry; it may create a duplicate.",
                },
            )
        try:
            await _briefing_delivery.schedule_briefing_delivery(
                occurrence=occurrence,
                audio_task_id=str(occurrence.audio_task_id) if occurrence.audio_task_id else None,
                watchlists_db=target_db,
                requested_adapters={adapter},
                confirmed_unknown_adapters={adapter}
                if payload.confirm_unknown_delivery_retry
                else set(),
            )
        except (SchedulerError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail="briefing_delivery_queue_unavailable") from exc
    else:
        try:
            await _briefing_fulfillment.retry_briefing_stage(
                user_id=resolved_user_id,
                occurrence_id=int(occurrence.id),
                stage=payload.stage,
                watchlists_db=target_db,
                collections_db=target_collections_db,
                regenerate=payload.regenerate,
                tenant_id=tenant_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    refreshed = target_db.get_briefing_occurrence(int(occurrence.id))
    return await _build_briefing_projection(
        occurrence=refreshed,
        current_user=current_user,
        resolved_user_id=resolved_user_id,
        watchlists_db=target_db,
        collections_db=target_collections_db,
    )


@router.post(
    "/runs/{run_id}/retry-audio",
    response_model=RunStageRetryResponse,
    summary="Retry only the audio briefing stage for a run",
)
async def retry_run_audio(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: retry audio for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_watchlists_db_for_user),
    collections_db: Any = Depends(get_collections_db_for_user),
) -> RunStageRetryResponse:
    """Retry the audio briefing stage for a completed or failed watchlist run."""
    _enforce_runs_admin_if_configured(current_user)
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    tenant_id = await _resolve_watchlist_workflow_tenant_id(
        current_user=current_user,
        resolved_user_id=resolved_user_id,
    )
    target_collections_db = None
    if _looks_like_collections_db(collections_db):
        target_collections_db = _resolve_collections_db_for_target_user(
            current_user=current_user,
            current_db=collections_db,
            target_user_id=resolved_user_id,
        )
    try:
        run = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    try:
        job = target_db.get_job(run.job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None

    if target_collections_db is not None:
        occurrence = _run_briefing_occurrence_or_none(target_db, run_id)
        if occurrence is not None:
            stages = _parse_json_object(occurrence.stages_json)
            audio_stages = (
                "compose_audio_script",
                "persist_audio_script",
                "generate_audio",
                "persist_audio",
            )
            retry_stage = next(
                (
                    name
                    for name in audio_stages
                    if _parse_json_object(stages.get(name)).get("status") in {"failed", "not_started"}
                ),
                None,
            )
            if retry_stage is None:
                raise HTTPException(status_code=409, detail="stage_already_ready")
            result = await _briefing_fulfillment.retry_briefing_stage(
                user_id=resolved_user_id,
                occurrence_id=int(occurrence.id),
                stage=retry_stage,
                watchlists_db=target_db,
                collections_db=target_collections_db,
                tenant_id=tenant_id,
            )
            return RunStageRetryResponse(
                run_id=run_id,
                stage="audio",
                retried=True,
                task_id=result.audio_task_id,
                output_id=result.output_id,
            )

    output_prefs = _parse_json_object(getattr(job, "output_prefs_json", None))
    contract = get_briefing_contract(
        output_prefs,
        scheduled=bool(getattr(job, "schedule_expr", None)),
    )
    if not contract["audio"]["enabled"]:
        run_stats = _parse_json_object(getattr(run, "stats_json", None))
        if not run_stats.get("audio_briefing_task_id"):
            raise HTTPException(status_code=400, detail="audio_not_configured")
    output_prefs = normalize_briefing_output_prefs(
        output_prefs,
        scheduled=bool(getattr(job, "schedule_expr", None)),
    ).output_prefs
    output_prefs[BRIEFING_PIPELINE_KEY]["audio"]["enabled"] = True

    from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
        persisted_audio_briefing_status,
        trigger_audio_briefing,
    )
    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        mirror_audio_projection,
        persist_audio_retry,
    )

    if str(getattr(run, "status", "")).lower() in {"running", "queued"}:
        raise HTTPException(status_code=409, detail="audio_retry_run_in_progress")
    audio_result = await trigger_audio_briefing(
        user_id=int(resolved_user_id),
        job_id=int(run.job_id),
        run_id=run_id,
        output_prefs=output_prefs,
        db=target_db,
        tenant_id=tenant_id,
    )
    if not audio_result.submitted:
        raise HTTPException(status_code=409, detail="audio_retry_not_queued")

    active_audio_projection = _retry_audio_projection(
        run_id,
        audio_result,
        persisted_audio_briefing_status(audio_result),
    )
    try:
        current = await run_in_threadpool(persist_audio_retry, target_db, run, active_audio_projection, audio_result)
    except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError) as exc:
        logger.error("watchlists.retry_audio failed to persist retry state for run={}: {}", run_id, exc)
        raise HTTPException(status_code=500, detail="audio_retry_state_update_failed") from exc
    if current is None:
        raise HTTPException(status_code=409, detail="audio_retry_superseded")
    if target_collections_db is not None:
        await run_in_threadpool(
            mirror_audio_projection, target_db, target_collections_db, current,
            active_audio_projection, user_id=int(resolved_user_id),
        )

    return RunStageRetryResponse(
        run_id=run_id,
        stage="audio",
        retried=True,
        task_id=str(audio_result.task_id),
    )


@router.post(
    "/runs/{run_id}/retry-delivery",
    response_model=RunStageRetryResponse,
    summary="Retry only the output delivery stage for a run",
)
async def retry_run_delivery(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: retry delivery for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
) -> RunStageRetryResponse:
    """Retry configured delivery channels for the latest watchlist output of a run."""
    _enforce_runs_admin_if_configured(current_user)
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    target_collections_db = _resolve_collections_db_for_target_user(
        current_user=current_user,
        current_db=collections_db,
        target_user_id=resolved_user_id,
    )
    try:
        run = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None

    occurrence = _run_briefing_occurrence_or_none(target_db, run_id)
    if occurrence is not None:
        contract = _parse_json_object(occurrence.contract_json)
        adapters = external_delivery_adapters(contract)
        stages = _parse_json_object(occurrence.stages_json)
        unknown = [
            adapter
            for adapter in adapters
            if _parse_json_object(stages.get(f"deliver:{adapter}")).get("outcome") == "unknown"
        ]
        if unknown:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "unknown_delivery_confirmation_required",
                    "message": "Delivery outcome is unknown. Use the briefing retry endpoint to review duplicate risk and confirm.",
                },
            )
        requested = {
            adapter
            for adapter in adapters
            if _parse_json_object(stages.get(f"deliver:{adapter}")).get("outcome") != "successful"
        }
        if not requested:
            raise HTTPException(status_code=409, detail="stage_already_ready")
        try:
            task_id = await _briefing_delivery.schedule_briefing_delivery(
                occurrence=occurrence,
                audio_task_id=str(occurrence.audio_task_id) if occurrence.audio_task_id else None,
                watchlists_db=target_db,
                requested_adapters=requested,
            )
        except (SchedulerError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail="briefing_delivery_queue_unavailable") from exc
        return RunStageRetryResponse(
            run_id=run_id,
            stage="delivery",
            retried=True,
            task_id=task_id,
            output_id=int(occurrence.output_id) if occurrence.output_id is not None else None,
        )

    output_rows = await _list_run_watchlist_outputs(target_collections_db, run_id, limit=20)
    if not output_rows:
        raise HTTPException(status_code=404, detail="output_not_found")

    selected_row = None
    selected_metadata: dict[str, Any] = {}
    fallback_row = None
    fallback_metadata: dict[str, Any] = {}
    for row in output_rows:
        metadata = _parse_output_metadata(row)
        if not _has_delivery_plan(metadata):
            continue
        if _is_canonical_delivery_output(row, metadata):
            selected_row = row
            selected_metadata = metadata
            break
        if fallback_row is None and not _is_audio_output_row(row, metadata):
            fallback_row = row
            fallback_metadata = metadata
    if selected_row is None and fallback_row is not None:
        selected_row = fallback_row
        selected_metadata = fallback_metadata
    if selected_row is None:
        raise HTTPException(status_code=400, detail="delivery_plan_not_found")

    output = await _row_to_output(selected_row, user_id=int(resolved_user_id))
    title = output.title or f"watchlist-output-{output.id}"
    output_format = output.format or getattr(selected_row, "format", None) or "md"
    delivery_plan = _external_delivery_plan(selected_metadata.get("delivery_plan"))
    is_delegated_retry = resolved_user_id != _safe_int(getattr(current_user, "id", None), -1)
    notifications = NotificationsService(
        user_id=int(resolved_user_id),
        user_email=None if is_delegated_retry else getattr(current_user, "email", None),
    )
    delivery_results: list[dict[str, Any]] = []
    chatbook_path_update: str | None = None

    email_cfg = delivery_plan.get("email") if isinstance(delivery_plan.get("email"), dict) else None
    if email_cfg and bool(email_cfg.get("enabled", True)):
        html_body, text_body = _build_email_bodies(
            output.content or "",
            output_format,
            title,
            email_cfg.get("body_format", "auto"),
        )
        attachments = None
        if email_cfg.get("attach_file", True) and output.content:
            ext = "html" if output_format == "html" else "md"
            attachments = [
                {
                    "filename": _build_watchlist_email_attachment_filename(title, output.id, ext),
                    "content": (output.content or "").encode("utf-8"),
                }
            ]
        email_result = await notifications.deliver_email(
            subject=email_cfg.get("subject") or title,
            html_body=html_body,
            text_body=text_body or None,
            recipients=email_cfg.get("recipients"),
            attachments=attachments,
            fallback_to_user_email=not is_delegated_retry,
        )
        delivery_results.append(_notification_delivery_summary(email_result))

    chat_cfg = delivery_plan.get("chatbook") if isinstance(delivery_plan.get("chatbook"), dict) else None
    if chat_cfg and bool(chat_cfg.get("enabled", True)):
        chat_metadata = dict(chat_cfg.get("metadata") or {})
        chat_metadata.update(
            {
                "job_id": int(getattr(run, "job_id", 0) or 0),
                "run_id": run_id,
                "output_id": output.id,
            }
        )
        chat_result = await run_in_threadpool(
            notifications.deliver_chatbook,
            title=chat_cfg.get("title") or title,
            content=output.content or "",
            description=chat_cfg.get("description"),
            metadata=chat_metadata,
            provider=chat_cfg.get("provider", "watchlists"),
            model=chat_cfg.get("model", "watchlists"),
            conversation_id=chat_cfg.get("conversation_id"),
        )
        delivery_results.append(_notification_delivery_summary(chat_result))
        doc_id = chat_result.details.get("document_id")
        if chat_result.status == "stored" and doc_id is not None:
            chatbook_path_update = f"generated_document:{doc_id}"
            selected_metadata["chatbook_document_id"] = doc_id

    if not delivery_results:
        raise HTTPException(status_code=400, detail="delivery_channels_not_enabled")

    selected_metadata["deliveries"] = delivery_results
    selected_metadata.setdefault("delivery_retry_results", [])
    if isinstance(selected_metadata["delivery_retry_results"], list):
        selected_metadata["delivery_retry_results"].extend(delivery_results)
    selected_metadata["delivery_retry_at"] = _utcnow_iso()
    await run_in_threadpool(
        target_collections_db.patch_output_artifact_metadata,
        output.id,
        updates={
            key: selected_metadata[key]
            for key in ("deliveries", "delivery_retry_results", "delivery_retry_at", "chatbook_document_id")
            if key in selected_metadata
        },
        chatbook_path=chatbook_path_update,
    )

    return RunStageRetryResponse(
        run_id=run_id,
        stage="delivery",
        retried=True,
        output_id=int(output.id),
        delivery_results=delivery_results,
    )


@router.get(
    "/runs/{run_id}/diagnostics",
    response_model=RunDiagnosticsResponse,
    summary="Download a diagnostic bundle for a watchlist run",
)
async def get_run_diagnostics(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: fetch diagnostics for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
) -> RunDiagnosticsResponse:
    """Return run diagnostics, output summaries, and safe recovery affordances."""
    _enforce_runs_admin_if_configured(current_user)
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    target_collections_db = _resolve_collections_db_for_target_user(
        current_user=current_user,
        current_db=collections_db,
        target_user_id=resolved_user_id,
    )
    try:
        run = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None

    stats = _parse_json_object(getattr(run, "stats_json", None))
    run_payload = {
        "id": int(getattr(run, "id", run_id)),
        "job_id": int(getattr(run, "job_id", 0) or 0),
        "status": getattr(run, "status", None),
        "started_at": getattr(run, "started_at", None),
        "finished_at": getattr(run, "finished_at", None),
        "stats": stats,
        "error_msg": getattr(run, "error_msg", None),
    }

    job_payload: dict[str, Any] | None = None
    output_prefs: dict[str, Any] = {}
    contract = get_briefing_contract({}, scheduled=False)
    try:
        job = target_db.get_job(run.job_id)
        output_prefs = _parse_json_object(getattr(job, "output_prefs_json", None))
        contract = get_briefing_contract(
            output_prefs,
            scheduled=bool(getattr(job, "schedule_expr", None)),
        )
        job_payload = {
            "id": int(getattr(job, "id", run.job_id)),
            "name": getattr(job, "name", None),
            "schedule_expr": getattr(job, "schedule_expr", None),
            "active": getattr(job, "active", None),
            "watchlist_id": getattr(job, "watchlist_id", None),
            "output_auto_enabled": bool(contract["text"]["enabled"]),
            "audio_enabled": bool(contract["audio"]["enabled"]),
            "delivery_configured": any(
                bool(contract["delivery"][channel]["enabled"])
                for channel in ("email", "chatbook")
            ),
        }
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning("watchlists.diagnostics failed to load job metadata for run={}: {}", run_id, exc)

    output_rows = await _list_run_watchlist_outputs(target_collections_db, run_id, limit=25)
    outputs = [_output_row_summary(row) for row in output_rows]
    audio_task_id = stats.get("audio_briefing_task_id")
    audio_status = stats.get("audio_briefing_status")
    audio_reason = stats.get("audio_briefing_reason")
    audio_payload = None
    if audio_status or audio_task_id or audio_reason:
        audio_payload = {
            "task_id": audio_task_id,
            "status": audio_status,
        }
        if audio_reason:
            audio_payload["reason"] = audio_reason

    return RunDiagnosticsResponse(
        run_id=run_id,
        generated_at=_utcnow_iso(),
        run=run_payload,
        job=job_payload,
        outputs=outputs,
        audio=audio_payload,
        recovery={
            "can_retry_full_run": bool(run_payload.get("job_id")),
            "can_retry_delivery": any(output.get("delivery_plan_present") for output in outputs),
            "can_retry_audio": bool(audio_task_id or contract["audio"]["enabled"]),
        },
    )


# --------------------
# Audio Briefing
# --------------------

_SCHEDULER_AUDIO_STATUS_MAP = {
    "queued": "queued",
    "pending": "pending",
    "running": "running",
    "completed": "completed",
    "failed": "failed",
    "dead": "dead",
    "cancelled": "cancelled",
    "canceled": "cancelled",
}


async def _get_audio_scheduler_task_status(task_id: str) -> dict[str, Any] | None:
    """Return a safe Scheduler status snapshot for a Watchlists audio task."""
    try:
        scheduler = await _Scheduler.get_existing_global_scheduler()
        if scheduler is None:
            return None
        task = await scheduler.get_task(task_id)
    except asyncio.CancelledError:
        raise
    except SchedulerError as exc:
        logger.warning(
            "Watchlists audio: scheduler status lookup failed for task {} (error_type={})",
            task_id,
            type(exc).__name__,
        )
        return None
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(
            "Watchlists audio: scheduler status lookup failed for task {} (error_type={})",
            task_id,
            type(exc).__name__,
        )
        return None
    if task is None:
        return None

    raw_status = getattr(getattr(task, "status", None), "value", None) or str(getattr(task, "status", "unknown"))
    raw_status = raw_status.rsplit(".", 1)[-1].lower()
    status_value = _SCHEDULER_AUDIO_STATUS_MAP.get(raw_status, "unknown")
    result: dict[str, Any] = {
        "task_id": task_id,
        "status": status_value,
        "queue_name": getattr(task, "queue_name", None),
    }
    if getattr(task, "error", None):
        result["fallback_reason"] = "scheduler_task_error"
    return result


def _pending_audio_scheduler_fallback(run_id: int, task_id: Any) -> dict[str, Any]:
    """Build the safe pending response used before workflow artifacts exist."""
    return {
        "run_id": run_id,
        "task_id": task_id,
        "status": "pending",
        "queue_name": "workflows",
        "audio_uri": None,
        "download_url": None,
        "fallback_reason": "workflow_run_not_started",
    }


async def _audio_scheduler_status_or_pending(run_id: int, task_id: Any) -> dict[str, Any]:
    """Return Scheduler status for an audio task, or a safe pending fallback."""
    scheduler_status = await _get_audio_scheduler_task_status(str(task_id))
    if scheduler_status:
        return {
            "run_id": run_id,
            **scheduler_status,
            "audio_uri": None,
            "download_url": None,
        }
    return _pending_audio_scheduler_fallback(run_id, task_id)


def _get_watchlists_workflow_db() -> Any:
    """Resolve the Workflows DB through the same factory path as Scheduler/Workflows APIs."""
    from tldw_Server_API.app.core.DB_Management.DB_Manager import (
        create_workflows_database,
        get_content_backend_instance,
    )

    return create_workflows_database(backend=get_content_backend_instance())


def _workflow_run_identifier(workflow_run: Any) -> Any:
    """Return a Workflow run id across dict, SQLite, and backend row shapes."""
    if isinstance(workflow_run, dict):
        return workflow_run.get("run_id") or workflow_run.get("id")
    return getattr(workflow_run, "run_id", None) or getattr(workflow_run, "id", None)


def _list_workflow_audio_artifacts(workflow_db: Any, workflow_run_id: Any) -> list[Any]:
    """List Workflow artifacts using whichever artifact API the backing DB exposes."""
    if workflow_run_id is None:
        return []
    try:
        artifacts = workflow_db.list_artifacts(run_id=workflow_run_id)
        if isinstance(artifacts, list):
            return artifacts
    except AttributeError:
        pass
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        pass
    try:
        return list(workflow_db.list_artifacts_for_run(str(workflow_run_id)) or [])
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        return []


def _audio_projection_response(
    projection: dict[str, Any],
    *,
    run_id: int,
    task_id: Any,
    queue_name: str | None = None,
) -> dict[str, Any]:
    """Shape the public audio response without exposing raw filesystem artifact URIs."""
    response = {
        "run_id": run_id,
        "task_id": projection.get("task_id") or (str(task_id) if task_id is not None else None),
        "queue_name": queue_name,
        "status": projection.get("status") or "unknown",
        "audio_uri": None,
        "download_url": projection.get("download_url"),
        "artifact_id": projection.get("artifact_id"),
        "size_bytes": projection.get("size_bytes"),
        "mime_type": projection.get("mime_type"),
        "script_artifact": projection.get("script_artifact"),
        "speaker_artifacts": projection.get("speaker_artifacts") or [],
        "final_artifact": projection.get("final_artifact"),
        "fallback_reason": projection.get("fallback_reason"),
        "audio_request_id": projection.get("audio_request_id"),
        "workflow_run_id": projection.get("workflow_run_id"),
        "schema_version": projection.get("schema_version", 1),
        "synced_at": projection.get("synced_at"),
        "stale": projection.get("stale"),
        "superseded_by": projection.get("superseded_by"),
        "error": projection.get("error"),
    }
    return response


def _nonempty_audio_status_value(value: Any) -> str | None:
    """Return a trimmed audio status/reason/request string when one is present."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _audio_no_task_projection_from_stats(stats: dict[str, Any]) -> dict[str, Any] | None:
    """Build a public audio status response for requested audio that never enqueued a task."""
    audio = stats["audio"] if isinstance(stats.get("audio"), dict) else {}
    requested = (
        stats.get("audio_briefing_requested") is True
        or stats.get("generate_audio") is True
        or audio.get("requested") is True
        or audio.get("enabled") is True
    )
    status = (
        _nonempty_audio_status_value(stats.get("audio_briefing_status"))
        or _nonempty_audio_status_value(stats.get("audio_status"))
        or _nonempty_audio_status_value(audio.get("status"))
    )
    fallback_reason = (
        _nonempty_audio_status_value(stats.get("audio_briefing_reason"))
        or _nonempty_audio_status_value(stats.get("audio_briefing_error"))
        or _nonempty_audio_status_value(audio.get("fallback_reason"))
        or _nonempty_audio_status_value(audio.get("reason"))
        or _nonempty_audio_status_value(audio.get("error"))
    )
    audio_request_id = (
        _nonempty_audio_status_value(stats.get("audio_request_id"))
        or _nonempty_audio_status_value(audio.get("audio_request_id"))
    )
    workflow_run_id = _nonempty_audio_status_value(audio.get("workflow_run_id"))
    schema_version = audio.get("schema_version") if isinstance(audio.get("schema_version"), int) else 1
    synced_at = _nonempty_audio_status_value(audio.get("synced_at"))

    if not (requested or status or fallback_reason or audio_request_id or workflow_run_id):
        return None

    return {
        "task_id": None,
        "status": status or "unknown",
        "download_url": None,
        "artifact_id": None,
        "size_bytes": None,
        "mime_type": None,
        "script_artifact": None,
        "speaker_artifacts": [],
        "final_artifact": None,
        "fallback_reason": fallback_reason,
        "audio_request_id": audio_request_id,
        "workflow_run_id": workflow_run_id,
        "schema_version": schema_version,
        "synced_at": synced_at,
        "stale": audio.get("stale") if isinstance(audio.get("stale"), bool) else None,
        "superseded_by": _nonempty_audio_status_value(audio.get("superseded_by")),
        "error": _nonempty_audio_status_value(stats.get("audio_briefing_error"))
        or _nonempty_audio_status_value(audio.get("error")),
    }


def _looks_like_collections_db(collections_db: Any) -> bool:
    """Return whether an injected dependency behaves like the Collections DB facade."""
    return callable(getattr(collections_db, "list_output_artifacts", None))


@router.get(
    "/runs/{run_id}/audio",
    summary="Get audio briefing artifact for a run",
    response_model=WatchlistRunAudioResponse,
)
async def get_run_audio(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: fetch run audio info for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db: Any = Depends(get_watchlists_db_for_user),
    collections_db: Any = Depends(get_collections_db_for_user),
) -> dict[str, Any]:
    """Return audio briefing artifact metadata for a watchlist run.

    Looks up the workflow run that was triggered by this watchlist run
    (via metadata) and returns the audio artifact info including download URL.
    """
    _enforce_runs_admin_if_configured(current_user)
    resolved_user_id, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    try:
        run = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None

    # Check the run stats for audio_briefing_task_id
    stats: dict[str, Any] = {}
    try:
        stats = json.loads(run.stats_json or "{}") if run.stats_json else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        stats = {}

    audio_stats = stats["audio"] if isinstance(stats.get("audio"), dict) else {}
    task_id = (
        stats.get("audio_briefing_task_id")
        or stats.get("audio_task_id")
        or audio_stats.get("task_id")
    )
    if not task_id:
        no_task_projection = _audio_no_task_projection_from_stats(stats)
        if no_task_projection:
            return _audio_projection_response(
                no_task_projection,
                run_id=run_id,
                task_id=None,
            )
        raise HTTPException(status_code=404, detail="no_audio_briefing_for_run")

    audio_request_id = stats.get("audio_request_id")
    if not audio_request_id and isinstance(stats.get("audio"), dict):
        audio_request_id = stats["audio"].get("audio_request_id")

    target_collections_db = None
    if _looks_like_collections_db(collections_db):
        target_collections_db = _resolve_collections_db_for_target_user(
            current_user=current_user,
            current_db=collections_db,
            target_user_id=resolved_user_id,
        )

    from tldw_Server_API.app.core.Watchlists.audio_artifact_projection import (
        apply_scheduler_status_to_audio_projection,
        build_audio_projection,
        find_matching_workflow_run,
        get_mirrored_audio_projection,
        mirror_audio_projection,
    )

    mirrored_projection = get_mirrored_audio_projection(run)

    async def respond(projection: dict[str, Any], queue_name: str | None = None) -> dict[str, Any]:
        if target_collections_db is not None:
            mirrored = await run_in_threadpool(
                mirror_audio_projection, target_db, target_collections_db, run, projection,
                user_id=int(resolved_user_id),
            )
            if not mirrored:
                try:
                    latest = get_mirrored_audio_projection(await run_in_threadpool(target_db.get_run, run_id))
                except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError):
                    latest = None
                if latest is not None and latest != mirrored_projection:
                    return _audio_projection_response(latest, run_id=run_id, task_id=latest.get("task_id"))
        return _audio_projection_response(projection, run_id=run_id, task_id=task_id, queue_name=queue_name)

    try:
        wf_db = await run_in_threadpool(_get_watchlists_workflow_db)
        tenant_id = await _resolve_watchlist_workflow_tenant_id(
            current_user=current_user,
            resolved_user_id=int(resolved_user_id),
        )
        matching_run = await run_in_threadpool(
            find_matching_workflow_run,
            wf_db,
            tenant_id=tenant_id,
            user_id=str(resolved_user_id),
            job_id=getattr(run, "job_id", None),
            run_id=run_id,
            audio_request_id=str(audio_request_id) if audio_request_id else None,
        )
        matching_run_id = _workflow_run_identifier(matching_run) if matching_run else None
        if not matching_run_id:
            if mirrored_projection:
                return await respond(mirrored_projection)
            return await _audio_scheduler_status_or_pending(run_id, task_id)

        artifacts = await run_in_threadpool(_list_workflow_audio_artifacts, wf_db, matching_run_id)
        projection = build_audio_projection(
            run_id=run_id,
            task_id=task_id,
            audio_request_id=str(audio_request_id) if audio_request_id else None,
            workflow_run=matching_run,
            artifacts=artifacts,
        )

        queue_name = None
        if not projection.get("final_artifact"):
            scheduler_status = await _get_audio_scheduler_task_status(str(task_id))
            if scheduler_status:
                queue_name = scheduler_status.get("queue_name")
                projection = apply_scheduler_status_to_audio_projection(projection, scheduler_status)
        return await respond(projection, queue_name)

    except HTTPException:
        raise
    except asyncio.CancelledError:
        raise
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        if mirrored_projection:
            return await respond(mirrored_projection)
        logger.opt(exception=exc).warning(f"Failed to look up audio artifact for run {run_id}")
        return {
            "run_id": run_id,
            "task_id": task_id,
            "status": "unknown",
            "audio_uri": None,
            "download_url": None,
            "script_artifact": None,
            "speaker_artifacts": [],
            "final_artifact": None,
            "fallback_reason": "artifact_lookup_failed",
            "error": "artifact_lookup_failed",
        }


# --------------------
# CSV Exports (Admin convenience)
# --------------------


@router.get(
    "/runs/{run_id}/tallies.csv",
    response_class=PlainTextResponse,
    responses={
        200: {
            "description": "Watchlist run filter tallies exported as CSV.",
            "content": {
                "text/csv; charset=utf-8": {},
            },
        },
    },
    summary="Export filter tallies for a run as CSV",
)
async def export_run_tallies_csv(
    run_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: export run tallies for another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _enforce_runs_admin_if_configured(current_user)
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    try:
        r = target_db.get_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    try:
        stats = json.loads(r.stats_json or "{}") if r.stats_json else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        stats = {}
    tallies = stats.get("filter_tallies") if isinstance(stats, dict) else None
    headers = ["run_id", "filter_key", "count"]
    out_lines = [",".join(headers)]
    if isinstance(tallies, dict):
        for k, v in tallies.items():
            try:
                out_lines.append(",".join([str(run_id), json.dumps(str(k)), str(int(v))]))
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                continue
    filename = f"watchlists_run_{run_id}_tallies_{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}.csv"
    return PlainTextResponse(
        "\n".join(out_lines),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


# --------------------
# Scraped items
# --------------------
@router.get("/items/smart-counts", response_model=ScrapedItemSmartCountsResponse, summary="Get smart feed counts")
async def get_scraped_item_smart_counts(
    run_id: int | None = Query(None),
    job_id: int | None = Query(None),
    source_id: int | None = Query(None),
    group_id: int | None = Query(None, ge=1),
    watchlist_id: int | None = Query(None, ge=1),
    status: str | None = Query(None),
    is_read: bool | None = Query(None),
    reviewed: bool | None = Query(None),
    queued_for_briefing: bool | None = Query(None),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: list item counts for another user ID.",
    ),
    q: str | None = Query(None, description="Search by title/summary/content substring"),
    since: str | None = Query(None, description="ISO date filter (created_at >= since)"),
    until: str | None = Query(None, description="ISO date filter (created_at <= until)"),
    has_alert: bool | None = Query(None, description="Filter counts by whether items have content alerts"),
    alert_status: WatchlistContentAlertStatus | None = Query(
        None, description="Filter counts by linked content alert status"
    ),
    alert_severity: WatchlistContentAlertSeverity | None = Query(
        None, description="Filter counts by linked content alert severity"
    ),
    alert_rule_id: int | None = Query(None, ge=1, description="Filter counts by linked content alert rule ID"),
    queue_run_id: int | None = Query(None, description="Optional queued-count run filter"),
    today_since: str | None = Query(None, description="Optional client-local start-of-day ISO timestamp for today counts"),
    include_noise: bool | None = Query(None, description="Set false to exclude filtered/duplicate noise items from counts"),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    await run_in_threadpool(_ensure_watchlist_exists, target_db, watchlist_id)
    if today_since:
        try:
            parsed_today = datetime.fromisoformat(today_since.replace("Z", "+00:00"))
            if parsed_today.tzinfo is None:
                parsed_today = parsed_today.replace(tzinfo=timezone.utc)
            effective_today_since = parsed_today.astimezone(timezone.utc).isoformat()
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid_today_since") from None
    else:
        effective_today_since = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    try:
        counts = await run_in_threadpool(
            target_db.get_item_smart_counts,
            run_id=run_id,
            job_id=job_id,
            source_id=source_id,
            group_id=group_id,
            watchlist_id=watchlist_id,
            status=status,
            is_read=is_read,
            reviewed=reviewed,
            queued_for_briefing=queued_for_briefing,
            search=q,
            since=since,
            until=until,
            has_alert=has_alert,
            alert_status=alert_status,
            alert_severity=alert_severity,
            alert_rule_id=alert_rule_id,
            queue_run_id=queue_run_id,
            today_since=effective_today_since,
            include_noise=include_noise,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ScrapedItemSmartCountsResponse(**counts)


@router.get("/items", response_model=ScrapedItemsListResponse, summary="List scraped items across runs")
async def list_scraped_items(
    run_id: int | None = Query(None),
    job_id: int | None = Query(None),
    source_id: int | None = Query(None),
    group_id: int | None = Query(None, ge=1),
    watchlist_id: int | None = Query(None, ge=1),
    status: str | None = Query(None),
    is_read: bool | None = Query(None),
    reviewed: bool | None = Query(None),
    queued_for_briefing: bool | None = Query(None),
    sort: ScrapedItemSortMode | None = Query(None, description="Server-side item sort mode"),
    has_alert: bool | None = Query(None, description="Filter items by whether they have content alerts"),
    alert_status: WatchlistContentAlertStatus | None = Query(
        None, description="Filter items by linked content alert status"
    ),
    alert_severity: WatchlistContentAlertSeverity | None = Query(
        None, description="Filter items by linked content alert severity"
    ),
    alert_rule_id: int | None = Query(None, ge=1, description="Filter items by linked content alert rule ID"),
    include_alert_summary: bool = Query(False, description="Include compact content-alert summary per item"),
    include_noise: bool | None = Query(None, description="Set false to exclude filtered/duplicate noise items"),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: list items for another user ID.",
    ),
    q: str | None = Query(None, description="Search by title/summary/content substring"),
    since: str | None = Query(None, description="ISO date filter (created_at >= since)"),
    until: str | None = Query(None, description="ISO date filter (created_at <= until)"),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    limit = size
    offset = (page - 1) * limit
    await run_in_threadpool(_ensure_watchlist_exists, target_db, watchlist_id)
    if run_id is None and job_id is None:
        await _reader_request(watchlist_upgrade.require_reviewed, target_db)
    try:
        rows, total = await run_in_threadpool(
            target_db.list_items,
            run_id=run_id,
            job_id=job_id,
            source_id=source_id,
            group_id=group_id,
            watchlist_id=watchlist_id,
            status=status,
            is_read=is_read,
            reviewed=reviewed,
            queued_for_briefing=queued_for_briefing,
            search=q,
            since=since,
            until=until,
            sort=sort,
            has_alert=has_alert,
            alert_status=alert_status,
            alert_severity=alert_severity,
            alert_rule_id=alert_rule_id,
            include_alert_summary=include_alert_summary,
            include_noise=include_noise,
            limit=limit,
            offset=offset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    items = [_row_to_scraped_item(r) for r in rows]
    if target_db is db and any(item.read_origin == "filing" for item in items):
        await run_in_threadpool(smart_folders.FolderService(db).annotate_items, items)
    return ScrapedItemsListResponse(
        items=items,
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
        ),
    )


@router.post(
    "/items/batch-update", response_model=ScrapedItemBatchUpdateResponse, summary="Batch update item triage flags"
)
async def batch_update_scraped_items(
    payload: ScrapedItemBatchUpdateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections=Depends(get_collections_db_for_user),
):
    await run_in_threadpool(_ensure_watchlist_exists, db, payload.watchlist_id)
    scope = payload.scope.model_dump(exclude_none=True) if payload.scope is not None else None
    try:
        result = await run_in_threadpool(
            db.batch_update_items,
            read_handler=ReadingSync(db, collections).update_entries if payload.is_read is not None else None,
            watchlist_id=payload.watchlist_id,
            item_ids=payload.item_ids,
            versions={key: version.model_dump(mode="json") for key, version in payload.versions.items()},
            scope=scope,
            is_read=payload.is_read,
            reviewed=payload.reviewed,
            status=payload.status,
            queued_for_briefing=payload.queued_for_briefing,
            limit=payload.limit,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    except ReaderConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    changed_patch: dict[str, Any] = {}
    if payload.is_read is not None:
        changed_patch["is_read"] = payload.is_read
    if payload.reviewed is not None:
        changed_patch["reviewed"] = payload.reviewed
    if payload.status is not None:
        changed_patch["status"] = payload.status
    if payload.queued_for_briefing is not None:
        changed_patch["queued_for_briefing"] = payload.queued_for_briefing
    if changed_patch and result.get("changed_ids"):
        now = _utcnow_iso()
        for row in await run_in_threadpool(db.get_items_by_ids, result["changed_ids"][:25]):
            await run_in_threadpool(
                record_watchlist_item_updated,
                user_id=current_user.id,
                item=row,
                patch=changed_patch,
                event_timestamp=now,
            )
    return ScrapedItemBatchUpdateResponse(**result)


@router.get(
    "/items/stories",
    response_model=ScrapedItemStoriesResponse,
    summary="Group items from different feeds that report the same story",
)
async def list_item_stories(
    item_ids: list[int] = Query(..., min_length=1, max_length=200),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
    media_db: Any | None = Depends(try_get_media_db_for_user),
) -> ScrapedItemStoriesResponse:
    def grouped() -> list[list[int]]:
        by_id = {item.id: item for item in db.get_items_by_ids(item_ids)}
        items = [by_id[item_id] for item_id in dict.fromkeys(item_ids) if item_id in by_id]
        clusters: dict[int, set[int]] = {}
        media_ids = [item.media_id for item in items if item.media_id]
        if media_db is not None and media_ids:
            try:
                clusters = media_db.list_claim_cluster_ids_for_media(media_ids)
            except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _MediaDatabaseError) as exc:
                # Clusters only add links; headlines still group without them.
                logger.warning("Claim clusters unavailable for story grouping: {}", type(exc).__name__)
        return group_stories(items, clusters)

    return ScrapedItemStoriesResponse(stories=await run_in_threadpool(grouped))


@router.get("/items/{item_id}", response_model=ScrapedItem, summary="Get a scraped item")
async def get_scraped_item(
    item_id: int = Path(..., ge=1),
    target_user_id: int | None = Query(
        None,
        ge=1,
        description="Admin-only: fetch an item from another user ID.",
    ),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _, target_db = await _resolve_target_watchlists_context(
        current_user=current_user,
        current_db=db,
        target_user_id=target_user_id,
    )
    try:
        row = await run_in_threadpool(target_db.get_item, item_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="item_not_found") from None
    return _row_to_scraped_item(row)


@router.patch("/items/{item_id}", response_model=ScrapedItem, summary="Update item flags")
async def update_scraped_item(
    item_id: int = Path(..., ge=1),
    payload: ScrapedItemUpdateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections=Depends(get_collections_db_for_user),
):
    try:
        before = await run_in_threadpool(db.get_item, item_id)
        if (
            (payload.uid is not None and str(payload.uid) != before.uid)
            or (payload.read_version is not None and payload.read_version != before.read_version)
            or (payload.review_version is not None and payload.review_version != before.review_writer)
        ):
            raise ReaderConflict("stale_reader_entry")
        row = await run_in_threadpool(
            db.update_item_flags,
            item_id,
            read_handler=ReadingSync(db, collections).update_entries if payload.is_read is not None else None,
            expected=before,
            version=payload.model_dump(mode="json", include={"uid", "read_version", "review_version"}),
            is_read=payload.is_read,
            reviewed=payload.reviewed,
            status=payload.status,
            queued_for_briefing=payload.queued_for_briefing,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="item_not_found") from None
    except ReaderConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    changed_patch: dict[str, Any] = {}
    if payload.is_read is not None and before.is_read != row.is_read:
        changed_patch["is_read"] = row.is_read
    if payload.reviewed is not None and bool(getattr(before, "reviewed", 0)) != bool(getattr(row, "reviewed", 0)):
        changed_patch["reviewed"] = bool(getattr(row, "reviewed", 0))
    if payload.status is not None and getattr(before, "status", None) != getattr(row, "status", None):
        changed_patch["status"] = getattr(row, "status", None)
    if payload.queued_for_briefing is not None and bool(getattr(before, "queued_for_briefing", 0)) != bool(
        getattr(row, "queued_for_briefing", 0)
    ):
        changed_patch["queued_for_briefing"] = bool(getattr(row, "queued_for_briefing", 0))

    if changed_patch:
        await run_in_threadpool(
            record_watchlist_item_updated,
            user_id=current_user.id,
            item=row,
            patch=changed_patch,
            event_timestamp=_utcnow_iso(),
        )
    return _row_to_scraped_item(row)


@router.get(
    "/{watchlist_id}/item-views", response_model=WatchlistItemSavedViewsList, summary="List saved item review views"
)
async def list_item_saved_views(
    watchlist_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ensure_watchlist_exists(db, watchlist_id)
    rows = db.list_item_saved_views(watchlist_id=watchlist_id)
    return WatchlistItemSavedViewsList(items=[_row_to_item_saved_view(row) for row in rows])


@router.post(
    "/{watchlist_id}/item-views",
    response_model=WatchlistItemSavedView,
    status_code=status.HTTP_201_CREATED,
    summary="Create a saved item review view",
)
async def create_item_saved_view(
    payload: WatchlistItemSavedViewCreate,
    watchlist_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ensure_watchlist_exists(db, watchlist_id)
    try:
        row = db.create_item_saved_view(
            watchlist_id=watchlist_id,
            name=payload.name,
            filters=payload.filters,
            sort=payload.sort,
            is_default=payload.is_default,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _row_to_item_saved_view(row)


@router.patch(
    "/{watchlist_id}/item-views/{view_id}",
    response_model=WatchlistItemSavedView,
    summary="Update a saved item review view",
)
async def update_item_saved_view(
    payload: WatchlistItemSavedViewUpdate,
    watchlist_id: int = Path(..., ge=1),
    view_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ensure_watchlist_exists(db, watchlist_id)
    fields = payload.model_dump(exclude_unset=True)
    try:
        row = db.update_item_saved_view(
            view_id=view_id,
            watchlist_id=watchlist_id,
            fields=fields,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="item_saved_view_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _row_to_item_saved_view(row)


@router.delete(
    "/{watchlist_id}/item-views/{view_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a saved item review view",
)
async def delete_item_saved_view(
    watchlist_id: int = Path(..., ge=1),
    view_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ensure_watchlist_exists(db, watchlist_id)
    deleted = db.delete_item_saved_view(view_id=view_id, watchlist_id=watchlist_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="item_saved_view_not_found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _output_preset_error_status(exc: ValueError) -> int:
    detail = str(exc)
    if detail == "output_preset_name_exists":
        return status.HTTP_409_CONFLICT
    return status.HTTP_400_BAD_REQUEST


@router.get(
    "/job-output-presets",
    response_model=WatchlistOutputPresetsList,
    summary="List saved monitor output presets",
)
async def list_output_presets(
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    rows = db.list_output_presets()
    return WatchlistOutputPresetsList(items=[_row_to_output_preset(row) for row in rows])


@router.post(
    "/job-output-presets",
    response_model=WatchlistOutputPreset,
    status_code=status.HTTP_201_CREATED,
    summary="Create a saved monitor output preset",
)
async def create_output_preset(
    payload: WatchlistOutputPresetCreate,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        row = db.create_output_preset(
            name=payload.name,
            description=payload.description,
            output_prefs=payload.output_prefs,
            is_default=payload.is_default,
        )
    except ValueError as exc:
        raise HTTPException(status_code=_output_preset_error_status(exc), detail=str(exc)) from exc
    return _row_to_output_preset(row)


@router.get(
    "/job-output-presets/{preset_id}",
    response_model=WatchlistOutputPreset,
    summary="Get a saved monitor output preset",
)
async def get_output_preset(
    preset_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        row = db.get_output_preset(preset_id=preset_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="output_preset_not_found") from None
    return _row_to_output_preset(row)


@router.patch(
    "/job-output-presets/{preset_id}",
    response_model=WatchlistOutputPreset,
    summary="Update a saved monitor output preset",
)
async def update_output_preset(
    payload: WatchlistOutputPresetUpdate,
    preset_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    fields = payload.model_dump(exclude_unset=True)
    try:
        row = db.update_output_preset(preset_id=preset_id, fields=fields)
    except KeyError:
        raise HTTPException(status_code=404, detail="output_preset_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=_output_preset_error_status(exc), detail=str(exc)) from exc
    return _row_to_output_preset(row)


@router.post(
    "/job-output-presets/{preset_id}/apply",
    response_model=WatchlistOutputPresetApplyResponse,
    summary="Apply a saved monitor output preset to output preferences",
)
async def apply_output_preset(
    payload: WatchlistOutputPresetApplyRequest,
    preset_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    try:
        output_prefs = db.apply_output_preset(
            preset_id=preset_id,
            base_output_prefs=payload.base_output_prefs,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="output_preset_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=_output_preset_error_status(exc), detail=str(exc)) from exc
    return WatchlistOutputPresetApplyResponse(output_prefs=output_prefs)


@router.delete(
    "/job-output-presets/{preset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a saved monitor output preset",
)
async def delete_output_preset(
    preset_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    deleted = db.delete_output_preset(preset_id=preset_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="output_preset_not_found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------
# Outputs
# --------------------
def _validate_report_runs(
    db: WatchlistsDatabase, items: list[Any], primary_run_id: int, watchlist_id: int
) -> None:
    """Verify each distinct run and monitor using the current user's database."""
    run_jobs = {(item.run_id, item.job_id) for item in items}
    if primary_run_id not in {run_id for run_id, _ in run_jobs} or len(run_jobs) < 2:
        raise HTTPException(status_code=400, detail="invalid_report_selection")
    try:
        for run_id, job_id in run_jobs:
            if db.get_run(run_id).job_id != job_id:
                raise HTTPException(status_code=400, detail="invalid_report_selection")
        for job_id in {job_id for _, job_id in run_jobs}:
            if db.get_job(job_id).watchlist_id != watchlist_id:
                raise HTTPException(status_code=400, detail="invalid_report_selection")
    except KeyError:
        raise HTTPException(status_code=400, detail="invalid_report_selection") from None


def _select_output_items(
    db: WatchlistsDatabase, payload: WatchlistOutputCreateRequest
) -> list[ScrapedItemRow]:
    """Resolve explicit items in scope or use the primary run's ingested items."""
    if payload.item_ids is not None:
        selected_ids = list(dict.fromkeys(payload.item_ids))
        by_id: dict[int, ScrapedItemRow] = {}
        for start in range(0, len(selected_ids), 500):
            page = db.get_items_by_ids(selected_ids[start:start + 500])
            by_id.update((row.id, row) for row in page)
        if not selected_ids or by_id.keys() != set(selected_ids):
            raise HTTPException(status_code=400, detail="items_not_found")
        items = [by_id[item_id] for item_id in selected_ids]
        if payload.selection_watchlist_id is not None:
            _validate_report_runs(db, items, payload.run_id, payload.selection_watchlist_id)
        elif any(it.run_id != payload.run_id for it in items):
            raise HTTPException(status_code=400, detail="items_must_belong_to_run")
    else:
        items, _ = db.list_items(run_id=payload.run_id, status="ingested", limit=1000, offset=0)

    if not items:
        raise HTTPException(status_code=400, detail="no_items_available")
    return items


@router.post("/outputs", response_model=WatchlistOutput, summary="Generate an output from scraped items")
async def create_output(
    payload: WatchlistOutputCreateRequest,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
    media_db=Depends(get_media_db_for_user),
):
    _output_policy.purge_expired_outputs(collections_db)
    try:
        run = db.get_run(payload.run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    try:
        job = db.get_job(run.job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None
    job_id = int(run.job_id)
    watchlist_id = getattr(job, "watchlist_id", None)
    combined = payload.selection_watchlist_id is not None
    if combined and watchlist_id != payload.selection_watchlist_id:
        raise HTTPException(status_code=400, detail="invalid_report_selection")
    if watchlist_id is None:
        default_watchlist = db.ensure_default_watchlist()
        db.backfill_default_watchlist_scope(int(default_watchlist.id))
        try:
            job = db.get_job(job_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="job_not_found") from None
        watchlist_id = getattr(job, "watchlist_id", None)
    watchlist_row = None
    if watchlist_id is not None:
        try:
            watchlist_row = db.get_watchlist(int(watchlist_id))
        except KeyError:
            raise HTTPException(status_code=404, detail="watchlist_not_found") from None

    job_prefs: dict[str, Any] = {}
    try:
        job_prefs = json.loads(job.output_prefs_json or "{}") if getattr(job, "output_prefs_json", None) else {}
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        job_prefs = {}
    if combined:
        # Storage follows the primary run. No monitor can opt other runs into processing.
        job_prefs = {"retention": job_prefs.get("retention")}
    contract = get_briefing_contract(
        job_prefs,
        scheduled=bool(getattr(job, "schedule_expr", None)),
    )
    retention_spec = job_prefs.get("retention") or {}
    job_default_retention = _safe_int(retention_spec.get("default_seconds"), DEFAULT_OUTPUT_TTL_SECONDS)
    job_temp_retention = _safe_int(retention_spec.get("temporary_seconds"), TEMP_OUTPUT_TTL_SECONDS)
    template_defaults = {} if combined else contract["text"]
    delivery_defaults = {} if combined else contract["delivery"]
    audio_defaults = {} if combined else contract["audio"]
    tts_brief_defaults = {}
    if isinstance(job_prefs.get("tts_brief"), dict):
        tts_brief_defaults = job_prefs.get("tts_brief") or {}
    elif isinstance(job_prefs.get("audio_brief"), dict):
        tts_brief_defaults = job_prefs.get("audio_brief") or {}

    items = _select_output_items(db, payload)
    item_models = [_row_to_scraped_item(it) for it in items]
    effective_report_preset = _resolve_report_preset(payload.report_preset, watchlist_row)
    included_item_ids = [int(getattr(item, "id")) for item in items]
    excluded_items = []
    excluded_total_count = 0
    if not combined and payload.include_excluded_items:
        excluded_items, excluded_total_count = db.report_exclusions(
            run_id=payload.run_id,
            included_ids=included_item_ids,
            explicit=payload.item_ids is not None,
            limit=REPORT_EXCLUDED_ITEMS_MAX,
        )
    source_rows = _source_rows_for_report(db, items)
    alerts_by_item: dict[int, list[Any]] = {}
    if watchlist_id is not None:
        alerts_by_item = db.list_content_alerts_for_items(
            int(watchlist_id),
            included_item_ids,
            limit=max(1000, len(included_item_ids) * 10),
        )
    report_snapshot = build_report_evidence_snapshot(
        watchlist_id=int(watchlist_id) if watchlist_id is not None else None,
        job=job,
        run=run,
        included_items=items,
        excluded_items=excluded_items,
        sources=source_rows,
        alerts=alerts_by_item,
        preset=effective_report_preset,
        generated_at=_utcnow_iso(),
    )
    report_snapshot["excluded_total_count"] = excluded_total_count
    report_snapshot["excluded_items_truncated"] = excluded_total_count > len(excluded_items)
    if not payload.allow_weak_evidence and report_snapshot.get("readiness", {}).get("state") == "warning":
        raise HTTPException(status_code=422, detail="report_readiness_warning")
    tts_generate_explicit = "generate_tts" in payload.model_fields_set
    _tts_brief = _output_policy.resolve_tts_brief(
        enabled=bool(tts_brief_defaults.get("enabled", False)),
        max_items=_safe_int(tts_brief_defaults.get("max_items"), DEFAULT_TTS_BRIEF_MAX_ITEMS),
        generate_tts=bool(payload.generate_tts),
        generate_tts_explicit=tts_generate_explicit,
        item_count=len(item_models),
    )
    effective_generate_tts = _tts_brief.generate
    tts_brief_auto = _tts_brief.auto
    tts_brief_max_items = _tts_brief.max_items

    configured_tts_template_name = tts_brief_defaults.get("template_name")
    configured_tts_model = tts_brief_defaults.get("model")
    configured_tts_voice = tts_brief_defaults.get("voice")
    configured_tts_speed = tts_brief_defaults.get("speed")

    effective_tts_template_name = payload.tts_template_name
    if not effective_tts_template_name and isinstance(configured_tts_template_name, str):
        effective_tts_template_name = configured_tts_template_name.strip() or None

    effective_tts_model = payload.tts_model
    if not effective_tts_model and isinstance(configured_tts_model, str):
        effective_tts_model = configured_tts_model.strip() or None

    effective_tts_voice = payload.tts_voice
    if not effective_tts_voice and isinstance(configured_tts_voice, str):
        effective_tts_voice = configured_tts_voice.strip() or None

    effective_tts_speed = payload.tts_speed
    if effective_tts_speed is None:
        effective_tts_speed = _safe_float(configured_tts_speed, None, minimum=0.25, maximum=4.0)

    effective_generate_audio = bool(payload.generate_audio)
    if "generate_audio" not in payload.model_fields_set:
        effective_generate_audio = bool(audio_defaults.get("enabled"))
    effective_target_audio_minutes = payload.target_audio_minutes
    if "target_audio_minutes" not in payload.model_fields_set:
        effective_target_audio_minutes = _safe_int(
            audio_defaults.get("target_minutes"),
            payload.target_audio_minutes,
        )

    effective_audio_model = payload.audio_model
    if not effective_audio_model and isinstance(audio_defaults.get("model"), str):
        effective_audio_model = audio_defaults.get("model").strip() or None

    effective_audio_voice = payload.audio_voice
    if not effective_audio_voice and isinstance(audio_defaults.get("voice"), str):
        effective_audio_voice = audio_defaults.get("voice").strip() or None

    effective_audio_speed = payload.audio_speed
    if effective_audio_speed is None:
        effective_audio_speed = _safe_float(
            audio_defaults.get("speed"),
            None,
            minimum=0.25,
            maximum=4.0,
        )

    effective_background_audio_uri = payload.background_audio_uri
    if not effective_background_audio_uri and isinstance(audio_defaults.get("background_audio_uri"), str):
        effective_background_audio_uri = audio_defaults.get("background_audio_uri").strip() or None
    if isinstance(effective_background_audio_uri, str):
        normalized_background_uri = effective_background_audio_uri.strip()
        if normalized_background_uri.lower() in {"none", "null"}:
            effective_background_audio_uri = None
        else:
            effective_background_audio_uri = normalized_background_uri

    effective_background_volume = payload.background_volume
    if effective_background_volume is None:
        effective_background_volume = _safe_float(
            audio_defaults.get("background_volume"),
            0.15,
            minimum=0.0,
            maximum=2.0,
        )
    if effective_background_volume is None:
        effective_background_volume = 0.15

    effective_background_delay_ms = payload.background_delay_ms
    if effective_background_delay_ms is None:
        effective_background_delay_ms = _safe_int(audio_defaults.get("background_delay_ms"), 0)
    if effective_background_delay_ms < 0:
        effective_background_delay_ms = 0
    if effective_background_delay_ms > 120000:
        effective_background_delay_ms = 120000

    effective_background_fade_seconds = payload.background_fade_seconds
    if effective_background_fade_seconds is None:
        effective_background_fade_seconds = _safe_float(
            audio_defaults.get("background_fade_seconds"),
            2.0,
            minimum=0.0,
            maximum=30.0,
        )
    if effective_background_fade_seconds is None:
        effective_background_fade_seconds = 2.0

    effective_audio_language = payload.audio_language
    if not effective_audio_language and isinstance(audio_defaults.get("language"), str):
        effective_audio_language = audio_defaults.get("language").strip() or None
    if not effective_audio_language:
        effective_audio_language = "en"

    effective_audio_llm_provider = payload.llm_provider
    if not effective_audio_llm_provider and isinstance(audio_defaults.get("llm_provider"), str):
        effective_audio_llm_provider = audio_defaults.get("llm_provider").strip() or None
    if not effective_audio_llm_provider:
        llm_cfg = job_prefs.get("llm") if isinstance(job_prefs.get("llm"), dict) else {}
        configured_provider = llm_cfg.get("provider") or llm_cfg.get("api_name")
        if isinstance(configured_provider, str):
            effective_audio_llm_provider = configured_provider.strip() or None

    effective_audio_llm_model = payload.llm_model
    if not effective_audio_llm_model and isinstance(audio_defaults.get("llm_model"), str):
        effective_audio_llm_model = audio_defaults.get("llm_model").strip() or None
    if not effective_audio_llm_model:
        llm_cfg = job_prefs.get("llm") if isinstance(job_prefs.get("llm"), dict) else {}
        configured_model = llm_cfg.get("model")
        if isinstance(configured_model, str):
            effective_audio_llm_model = configured_model.strip() or None

    effective_persona_summarize = bool(payload.persona_summarize)
    if "persona_summarize" not in payload.model_fields_set:
        effective_persona_summarize = bool(audio_defaults.get("persona_summarize", payload.persona_summarize))

    effective_persona_id = payload.persona_id
    if not effective_persona_id and isinstance(audio_defaults.get("persona_id"), str):
        effective_persona_id = audio_defaults.get("persona_id").strip() or None
    if isinstance(effective_persona_id, str):
        effective_persona_id = effective_persona_id.strip() or None

    effective_persona_provider = payload.persona_provider
    if not effective_persona_provider and isinstance(audio_defaults.get("persona_provider"), str):
        effective_persona_provider = audio_defaults.get("persona_provider").strip() or None
    if not effective_persona_provider:
        effective_persona_provider = effective_audio_llm_provider

    effective_persona_model = payload.persona_model
    if not effective_persona_model and isinstance(audio_defaults.get("persona_model"), str):
        effective_persona_model = audio_defaults.get("persona_model").strip() or None
    if not effective_persona_model:
        effective_persona_model = effective_audio_llm_model

    effective_voice_map = payload.voice_map
    if effective_voice_map is None and isinstance(audio_defaults.get("voice_map"), dict):
        effective_voice_map = audio_defaults.get("voice_map")

    effective_audio_cast = payload.audio_cast.model_dump(exclude_none=True) if payload.audio_cast else None
    if effective_audio_cast is None and isinstance(audio_defaults.get("cast"), dict):
        effective_audio_cast = audio_defaults.get("cast")

    template_name = payload.template_name or template_defaults.get("template_name")
    template_version = payload.template_version
    if template_version is None:
        configured_default_version = template_defaults.get("template_version")
        if configured_default_version is not None:
            try:
                parsed_default_version = int(configured_default_version)
                if parsed_default_version > 0:
                    template_version = parsed_default_version
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
                template_version = None
    if template_version is not None and not template_name:
        raise HTTPException(status_code=400, detail="template_version_requires_template_name")
    template_record = None
    output_template = None
    if template_name:
        try:
            output_template = collections_db.get_output_template_by_name(template_name)
        except KeyError:
            output_template = None
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:  # noqa: BLE001
            logger.error(f"Watchlists template lookup failed: {exc}")
            raise HTTPException(status_code=500, detail="template_lookup_failed") from exc
        if output_template:
            if template_version is not None:
                raise HTTPException(status_code=400, detail="template_version_not_supported_for_outputs_template")
            if output_template.format not in {"md", "html"}:
                raise HTTPException(status_code=400, detail="template_format_not_supported")
        else:
            template_record = _load_owned_template(current_user, template_name, template_version)
    template_format = None
    if output_template:
        template_format = output_template.format
    elif template_record:
        template_format = template_record.format

    output_format = payload.format or template_defaults.get("format") or (template_format or "md")
    if output_format not in {"md", "html"}:
        raise HTTPException(status_code=400, detail="invalid_format")

    # LLM summarization (opt-in via payload.summarize)
    llm_summaries: dict[int, str] = {}
    if payload.summarize:
        llm_provider = payload.llm_provider
        if not llm_provider:
            llm_cfg = job_prefs.get("llm") or job_prefs.get("summarize") or {}
            llm_provider = llm_cfg.get("provider") or llm_cfg.get("api_name")
        if not llm_provider:
            raise HTTPException(
                status_code=400,
                detail="llm_provider_required: set llm_provider in request or job output_prefs.llm.provider",
            )
        # Usage quotas (§4a) before any summary call or output; the summaries run on the user's own key, if any.
        own_key = await enforce_llm_quota_on_own_key(current_user.id, llm_provider, model=payload.llm_model)
        items_for_summary = [
            {
                "id": getattr(it, "id", None),
                "title": getattr(it, "title", None),
                "summary": getattr(it, "summary", None),
                "content": getattr(it, "content", None),
            }
            for it in items
        ]
        try:
            items_for_summary = await _outputs_service.summarize_items_for_output(
                items_for_summary, api_name=llm_provider, provider_credentials=own_key,
                model_override=payload.llm_model,
                custom_prompt=payload.summarize_prompt,
            )
            for entry in items_for_summary:
                item_id = entry.get("id")
                if item_id is not None and entry.get("llm_summary"):
                    llm_summaries[int(item_id)] = entry["llm_summary"]
        except LLMQuotaExceededError:
            raise  # a 402, not a non-critical summarization failure
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(f"Watchlists output summarization failed (non-critical): {exc}")

    # Backend grouping (sync, fast — tag/source/custom modes only; topic is async)
    output_groups: list[dict[str, Any]] = []
    if payload.grouping and payload.grouping.group_by != "topic":
        source_name_map = {sid: row.name or f"Source {sid}" for sid, row in source_rows.items()}
        items_as_dicts = []
        for itm in item_models:
            if hasattr(itm, "model_dump"):
                items_as_dicts.append(itm.model_dump())
            else:
                items_as_dicts.append(
                    {"id": itm.id, "title": itm.title, "tags": itm.tags, "source_id": itm.source_id, "url": itm.url}
                )
        output_groups = group_watchlist_items(items_as_dicts, payload.grouping.model_dump(), source_name_map=source_name_map)

    version = await run_in_threadpool(collections_db.allocate_watchlist_output_version, payload.run_id)
    job_name = getattr(job, "name", None) or f"Job-{job.id}"
    default_title = f"Combined report {version}" if combined else f"{job_name}-Output-{version}"
    title = payload.title or default_title
    context = _build_output_context(title, job, run, item_models, groups=output_groups)
    context["report"] = {
        "preset": effective_report_preset,
        "readiness": report_snapshot.get("readiness", {}),
        "source_summary": report_snapshot.get("source_summary", {}),
        "included_items": report_snapshot.get("included_items", []) if payload.include_evidence_table else [],
        "excluded_items": report_snapshot.get("excluded_items", []) if payload.include_excluded_items else [],
        "included_count": report_snapshot.get("included_count", 0),
        "excluded_count": report_snapshot.get("excluded_count", 0),
        "alert_count": report_snapshot.get("alert_count", 0),
    }

    # Grouped items are separate mappings from the flat template context.
    if llm_summaries:
        grouped_items = (item for group in output_groups for item in group["items"])
        for item_ctx in chain(context["items"], grouped_items):
            item_id = item_ctx.get("id")
            if item_id is not None and int(item_id) in llm_summaries:
                item_ctx["llm_summary"] = llm_summaries[int(item_id)]
        context["has_llm_summaries"] = True
    if output_template:
        context["template_name"] = output_template.name
        if output_template.description:
            context["template_description"] = output_template.description
        try:
            content = _render_template_with_context(output_template.body, context)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
            raise HTTPException(status_code=400, detail="template_render_failed") from exc
    elif template_record:
        context["template_name"] = template_record.name
        if template_record.description:
            context["template_description"] = template_record.description
        try:
            content = _render_template_with_context(template_record.content, context)
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
            raise HTTPException(status_code=400, detail="template_render_failed") from exc
    else:
        if output_format == "html":
            content = _render_default_html(title, item_models)
        else:
            content = _render_default_markdown(title, item_models)

    metadata: dict[str, Any] = {}
    if payload.metadata:
        with contextlib.suppress(_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
            metadata.update(payload.metadata)
    # Only validated options on this request may enroll its primary output.
    enrichment_fields = (
        "enrichment_status", "_enrichment_grouping_config", "_enrichment_summary_config",
        "summary_status", "grouping_status", "group_summary_status",
    )
    for key in (*enrichment_fields, "variant_of", "variant_kind"):
        metadata.pop(key, None)
    metadata.update(
        {
            "item_count": len(item_models),
            "item_ids": [itm.id for itm in item_models],
            "format": output_format,
            "type": payload.type,
            "job_id": job_id,
            "run_id": int(payload.run_id),
            "watchlist_id": int(watchlist_id) if watchlist_id is not None else None,
        }
    )
    if output_template:
        metadata["template_id"] = output_template.id
        metadata["template_name"] = output_template.name
        metadata["template_source"] = "outputs_templates"
        if output_template.description:
            metadata["template_description"] = output_template.description
    elif template_record:
        metadata["template_name"] = template_record.name
        metadata["template_version"] = template_record.version
        metadata["template_source"] = "watchlists_templates"
        if template_record.description:
            metadata["template_description"] = template_record.description
    if combined:
        metadata["contributing_run_ids"] = sorted({item.run_id for item in items})
    metadata["version"] = version
    metadata["origin"] = "watchlists"
    if tts_brief_auto:
        metadata["tts_brief_auto"] = True
        metadata["tts_brief_max_items"] = tts_brief_max_items

    # Grouping and summary enrichment metadata
    if output_groups:
        metadata["group_count"] = len(output_groups)
        metadata["group_by"] = payload.grouping.group_by if payload.grouping else None
    needs_async_enrichment = False
    if payload.briefing_summary and payload.briefing_summary.enabled:
        metadata["summary_status"] = "pending"
        needs_async_enrichment = True
    if payload.grouping and payload.grouping.group_by == "topic":
        metadata["grouping_status"] = "pending"
        needs_async_enrichment = True
    if payload.briefing_summary and payload.briefing_summary.per_group_summaries:
        metadata["group_summary_status"] = "pending"
        needs_async_enrichment = True
    if needs_async_enrichment:
        metadata["enrichment_status"] = "pending"
        if payload.grouping:
            metadata["_enrichment_grouping_config"] = payload.grouping.model_dump()
        if payload.briefing_summary:
            metadata["_enrichment_summary_config"] = payload.briefing_summary.model_dump()

    delivery_override = payload.deliveries.model_dump(exclude_none=True) if payload.deliveries else {}
    merged_delivery_plan = (
        _deep_merge_dict(delivery_defaults, delivery_override) if (delivery_defaults or delivery_override) else {}
    )
    delivery_plan = _external_delivery_plan(merged_delivery_plan)
    metadata.pop("delivery_plan", None)
    if delivery_plan:
        metadata["delivery_plan"] = delivery_plan

    retention = payload.retention_seconds
    if retention is None:
        retention = job_temp_retention if payload.temporary else job_default_retention
    expires_at = None
    if retention and retention > 0:
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=retention)).isoformat()
        metadata["retention_seconds"] = retention
        metadata["expires_at"] = expires_at
    metadata["temporary"] = bool(payload.temporary)
    metadata = {k: v for k, v in metadata.items() if v is not None}

    user_id = resolve_user_id_for_request(
        current_user,
        as_int=True,
        error_status=500,
        invalid_detail="invalid user_id",
    )
    try:
        out_dir = _outputs_dir_for_user(user_id)
        out_dir.mkdir(parents=True, exist_ok=True)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.error(f"watchlists outputs: failed to create outputs dir: {exc}")
        raise HTTPException(status_code=500, detail="storage_unavailable") from exc

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    base_metadata = dict(metadata)
    tags = sorted({t for itm in item_models for t in (itm.tags or []) if isinstance(t, str)})
    created_outputs: list[tuple[int, Any]] = []
    created_snapshot_paths: list[Any] = []
    template_id = output_template.id if output_template else None

    def _variant_metadata(
        *,
        output_type: str,
        output_format: str,
        variant_kind: str,
        variant_of: int,
    ) -> dict[str, Any]:
        meta = {key: value for key, value in base_metadata.items() if key not in enrichment_fields}
        meta["type"] = output_type
        meta["format"] = output_format
        meta["variant_of"] = variant_of
        meta["variant_kind"] = variant_kind
        return meta

    def _apply_template_meta(meta: dict[str, Any], tpl) -> None:
        if tpl is None:
            return
        meta["template_id"] = tpl.id
        meta["template_name"] = tpl.name
        meta["template_source"] = "outputs_templates"
        if getattr(tpl, "description", None):
            meta["template_description"] = tpl.description

    async def _persist_output_artifact(
        *,
        output_type: str,
        output_format: str,
        output_title: str,
        output_content: str | None,
        filename_suffix: str | None,
        meta: dict[str, Any],
        tpl,
        variant_of: int | None,
        template_id_override: int | None = None,
    ) -> Any:
        meta = dict(meta)
        if tpl is not None:
            _apply_template_meta(meta, tpl)
        filename = _build_output_filename(output_title, filename_suffix, ts, output_format)
        proposed = _resolve_output_path_for_user(user_id, filename)
        with reserved_output_file(proposed) as path:
            if output_format == "mp3":
                await _write_tts_audio_file(
                    rendered=output_content or "",
                    path=path,
                    tts_model=effective_tts_model,
                    tts_voice=effective_tts_voice,
                    tts_speed=effective_tts_speed,
                    template_row=tpl,
                    user_id=user_id,
                )
            else:
                try:
                    await run_in_threadpool(path.write_text, output_content or "", encoding="utf-8")
                except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
                    logger.error("watchlists outputs: failed to write output file")
                    raise HTTPException(status_code=500, detail="write_failed") from exc
            try:
                row = collections_db.create_output_artifact(
                    disambiguate_title=True,
                    type_=output_type,
                    title=output_title,
                    format_=output_format,
                    storage_path=path.name,
                    metadata_json=json.dumps(meta),
                    job_id=job_id,
                    run_id=payload.run_id,
                    media_item_id=None,
                    retention_until=expires_at,
                )
            except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError) as exc:
                logger.error("watchlists outputs: failed to insert output row")
                raise HTTPException(status_code=500, detail="db_insert_failed") from exc
        created_outputs.append((row.id, path))

        if payload.ingest_to_media_db:
            media_id = await _ingest_output_to_media_db(
                media_db=media_db,
                output_id=row.id,
                title=row.title,
                content=output_content or "",
                output_type=output_type,
                output_format=output_format,
                storage_path=row.storage_path,
                template_id=(tpl.id if tpl is not None else template_id_override),
                run_id=payload.run_id,
                item_ids=meta.get("item_ids", []),
                tags=tags,
                variant_of=variant_of,
            )
            row = collections_db.update_output_media_item_id(row.id, media_id)
        return row

    def _cleanup_outputs() -> None:
        for path in created_snapshot_paths:
            try:
                if path and hasattr(path, "exists") and path.exists():
                    path.unlink()
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"watchlists: cleanup failed to remove report snapshot {path}: {exc}")
        for oid, path in created_outputs:
            try:
                if path and hasattr(path, "exists") and path.exists():
                    path.unlink()
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
                logger.debug(f"watchlists: cleanup failed to remove file {path}: {exc}")
            try:
                collections_db.delete_output_artifact(oid, hard=True)
            except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError):
                logger.debug("watchlists: cleanup failed to delete artifact {}", oid)

    try:
        row = await _persist_output_artifact(
            output_type=payload.type,
            output_format=output_format,
            output_title=title,
            output_content=content,
            filename_suffix=None,
            meta=base_metadata,
            tpl=output_template,
            variant_of=None,
            template_id_override=template_id,
        )
        report_snapshot["output_id"] = int(row.id)
        proposed_snapshot = _resolve_output_path_for_user(user_id, _build_report_snapshot_filename(title, ts))
        with reserved_output_file(proposed_snapshot) as report_snapshot_path:
            report_snapshot_filename = report_snapshot_path.name
            await _write_report_snapshot_for_user(user_id, report_snapshot_filename, report_snapshot)
        created_snapshot_paths.append(report_snapshot_path)
        report_metadata = _report_metadata_from_snapshot(
            snapshot=report_snapshot, snapshot_path=report_snapshot_filename, preset=effective_report_preset,
        )
        metadata.update(report_metadata)
        row = collections_db.patch_output_artifact_metadata(
            row.id, updates={k: v for k, v in report_metadata.items() if v is not None},
        )

        if payload.generate_mece and payload.type != "mece_markdown":
            mece_tpl = None
            if payload.mece_template_name:
                try:
                    mece_tpl = collections_db.get_output_template_by_name(payload.mece_template_name)
                except KeyError:
                    raise HTTPException(status_code=404, detail="mece_template_not_found") from None
                if mece_tpl.type != "mece_markdown":
                    raise HTTPException(status_code=422, detail="invalid_mece_template")
            else:
                mece_tpl = collections_db.get_default_output_template_by_type("mece_markdown")
                if not mece_tpl:
                    raise HTTPException(status_code=404, detail="mece_template_not_found")
            try:
                mece_rendered = _render_template_with_context(mece_tpl.body, context)
            except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
                raise HTTPException(status_code=422, detail="mece_render_failed") from exc
            mece_meta = _variant_metadata(
                output_type=mece_tpl.type,
                output_format=mece_tpl.format,
                variant_kind="mece",
                variant_of=row.id,
            )
            await _persist_output_artifact(
                output_type=mece_tpl.type,
                output_format=mece_tpl.format,
                output_title=f"{title} (MECE)",
                output_content=mece_rendered,
                filename_suffix="mece",
                meta=mece_meta,
                tpl=mece_tpl,
                variant_of=row.id,
                template_id_override=None,
            )

        if effective_generate_tts:
            tts_tpl = None
            tts_rendered = None
            if effective_tts_template_name:
                try:
                    tts_tpl = collections_db.get_output_template_by_name(effective_tts_template_name)
                except KeyError:
                    raise HTTPException(status_code=404, detail="tts_template_not_found") from None
                if tts_tpl.type != "tts_audio":
                    raise HTTPException(status_code=422, detail="invalid_tts_template")
            else:
                tts_tpl = collections_db.get_default_output_template_by_type("tts_audio")
            if tts_tpl:
                try:
                    tts_rendered = _render_template_with_context(tts_tpl.body, context)
                except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
                    raise HTTPException(status_code=422, detail="tts_render_failed") from exc
            else:
                tts_rendered = _strip_html_for_tts(content) if output_format == "html" else content
            tts_rendered = tts_rendered or ""

            tts_meta = _variant_metadata(
                output_type="tts_audio",
                output_format="mp3",
                variant_kind="tts",
                variant_of=row.id,
            )
            await _persist_output_artifact(
                output_type="tts_audio",
                output_format="mp3",
                output_title=f"{title} (Audio)",
                output_content=tts_rendered,
                filename_suffix="audio",
                meta=tts_meta,
                tpl=tts_tpl,
                variant_of=row.id,
                template_id_override=None,
            )
    except (HTTPException, asyncio.CancelledError):
        _cleanup_outputs()
        raise
    except OutputFileWriteError as exc:
        _cleanup_outputs()
        logger.error("watchlists outputs: failed to write output file")
        raise HTTPException(status_code=500, detail="write_failed") from exc
    except (*_WATCHLISTS_NONCRITICAL_EXCEPTIONS, _DatabaseError) as exc:
        logger.error("watchlists outputs create failed")
        _cleanup_outputs()
        raise HTTPException(status_code=500, detail="output_create_failed") from exc

    output = await _row_to_output(row, user_id=user_id, content_override=content)

    notifications = NotificationsService(
        user_id=resolve_user_id_for_request(
            current_user,
            as_int=True,
            error_status=500,
            invalid_detail="invalid user_id",
        ),
        user_email=getattr(current_user, "email", None),
    )
    delivery_results: list[dict[str, Any]] = []
    chatbook_path_update: str | None = None
    metadata_update_needed = False
    before_delivery = dict(metadata)

    if effective_generate_audio:
        try:
            from tldw_Server_API.app.core.Watchlists.audio_briefing_workflow import (
                apply_audio_briefing_result_metadata,
                trigger_audio_briefing,
            )

            audio_result = await trigger_audio_briefing(
                user_id=user_id,
                job_id=job_id,
                run_id=payload.run_id,
                output_prefs={
                    "generate_audio": True,
                    "target_audio_minutes": effective_target_audio_minutes,
                    "audio_model": effective_audio_model,
                    "audio_voice": effective_audio_voice,
                    "audio_speed": effective_audio_speed,
                    "background_audio_uri": effective_background_audio_uri,
                    "background_volume": effective_background_volume,
                    "background_delay_ms": effective_background_delay_ms,
                    "background_fade_seconds": effective_background_fade_seconds,
                    "audio_language": effective_audio_language,
                    "llm_provider": effective_audio_llm_provider,
                    "llm_model": effective_audio_llm_model,
                    "persona_summarize": effective_persona_summarize,
                    "persona_id": effective_persona_id,
                    "persona_provider": effective_persona_provider,
                    "persona_model": effective_persona_model,
                    "voice_map": effective_voice_map,
                    "audio_cast": effective_audio_cast,
                },
                db=db,
            )
            apply_audio_briefing_result_metadata(metadata, audio_result, requested=True)
            with contextlib.suppress(_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
                run_stats = json.loads(run.stats_json or "{}") if getattr(run, "stats_json", None) else {}
                if not isinstance(run_stats, dict):
                    run_stats = {}
                apply_audio_briefing_result_metadata(run_stats, audio_result)
                await run_in_threadpool(db.update_run, run.id, stats_json=json.dumps(run_stats))
        except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
            logger.warning(
                "Watchlists output audio briefing enqueue failed for run {} (error_type={})",
                payload.run_id,
                type(exc).__name__,
            )
            metadata["audio_briefing_requested"] = True
            metadata["audio_briefing_status"] = "enqueue_failed"
            metadata.pop("audio_briefing_task_id", None)
            metadata.pop("audio_briefing_reason", None)
            metadata["audio_briefing_error"] = type(exc).__name__
            with contextlib.suppress(_WATCHLISTS_NONCRITICAL_EXCEPTIONS):
                run_stats = json.loads(run.stats_json or "{}") if getattr(run, "stats_json", None) else {}
                if not isinstance(run_stats, dict):
                    run_stats = {}
                run_stats["audio_briefing_status"] = "enqueue_failed"
                run_stats.pop("audio_briefing_task_id", None)
                run_stats.pop("audio_briefing_reason", None)
                run_stats["audio_briefing_error"] = type(exc).__name__
                await run_in_threadpool(db.update_run, run.id, stats_json=json.dumps(run_stats))
        metadata_update_needed = True

    if isinstance(delivery_plan, dict):
        email_cfg = delivery_plan.get("email") if isinstance(delivery_plan.get("email"), dict) else None
        if email_cfg and bool(email_cfg.get("enabled", True)):
            html_body, text_body = _build_email_bodies(
                output.content or "",
                (output.format or output_format),
                title,
                email_cfg.get("body_format", "auto"),
            )
            attachments = None
            if email_cfg.get("attach_file", True) and output.content:
                ext = "html" if (output.format or output_format) == "html" else "md"
                attachments = [
                    {
                        "filename": _build_watchlist_email_attachment_filename(title, output.id, ext),
                        "content": (output.content or "").encode("utf-8"),
                    }
                ]
            email_result = await notifications.deliver_email(
                subject=email_cfg.get("subject") or title,
                html_body=html_body,
                text_body=text_body or None,
                recipients=email_cfg.get("recipients"),
                attachments=attachments,
                fallback_to_user_email=True,
            )
            delivery_results.append(_notification_delivery_summary(email_result))
            metadata_update_needed = True

        chat_cfg = delivery_plan.get("chatbook") if isinstance(delivery_plan.get("chatbook"), dict) else None
        if chat_cfg and bool(chat_cfg.get("enabled", True)):
            chat_metadata = dict(chat_cfg.get("metadata") or {})
            chat_metadata.update(
                {
                    "job_id": job_id,
                    "run_id": payload.run_id,
                    "output_id": output.id,
                    "version": version,
                }
            )
            chat_result = notifications.deliver_chatbook(
                title=chat_cfg.get("title") or title,
                content=output.content or "",
                description=chat_cfg.get("description"),
                metadata=chat_metadata,
                provider=chat_cfg.get("provider", "watchlists"),
                model=chat_cfg.get("model", "watchlists"),
                conversation_id=chat_cfg.get("conversation_id"),
            )
            delivery_results.append(_notification_delivery_summary(chat_result))
            doc_id = chat_result.details.get("document_id")
            if chat_result.status == "stored" and doc_id is not None:
                chatbook_path_update = f"generated_document:{doc_id}"
                metadata.setdefault("chatbook_document_id", doc_id)
                metadata_update_needed = True

    if delivery_results:
        metadata["deliveries"] = delivery_results
        metadata_update_needed = True
    if metadata.get("delivery_plan") == {}:
        metadata.pop("delivery_plan", None)
        metadata_update_needed = True

    if metadata_update_needed or chatbook_path_update:
        # Only merge fields that delivery changed; a recovery worker may already have enriched this output.
        delta = {key: value for key, value in metadata.items() if value != before_delivery.get(key)}
        removed = tuple(key for key in before_delivery if key not in metadata)
        updated_row = collections_db.patch_output_artifact_metadata(
            output.id, updates=delta, remove=removed, chatbook_path=chatbook_path_update,
        )
        output = await _row_to_output(updated_row, user_id=user_id)

    if needs_async_enrichment:
        await _output_enrichment_handler.schedule_output_enrichment(
            output_id=int(output.id),
            user_id=int(user_id),
        )

    return output


@router.get("/outputs", response_model=WatchlistOutputsListResponse, summary="List generated outputs")
async def list_outputs(
    run_id: int | None = Query(None),
    job_id: int | None = Query(None),
    watchlist_id: int | None = Query(None, ge=1),
    delivery_status: str | None = Query(
        None,
        description="Filter outputs by delivery status (e.g. 'issues', 'failed', 'partial', 'pending', 'sent', 'stored')",
    ),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
):
    limit = size
    offset = (page - 1) * limit
    _output_policy.purge_expired_outputs(collections_db)
    scoped_job_ids: list[int] | None = None
    if watchlist_id is not None:
        _ensure_watchlist_exists(db, watchlist_id)
        scoped_job_ids = _list_watchlist_job_ids(db, watchlist_id)
    rows, total = collections_db.list_output_artifacts(
        run_id=run_id,
        job_id=job_id,
        job_ids=scoped_job_ids,
        limit=limit,
        offset=offset,
        metadata_origin="watchlists",
        delivery_status=delivery_status,
    )
    user_id = resolve_user_id_for_request(
        current_user,
        as_int=True,
        error_status=500,
        invalid_detail="invalid user_id",
    )
    items: list[WatchlistOutput] = []
    for row in rows:
        metadata = _parse_output_metadata(row)
        if metadata.get("origin") != "watchlists":
            continue
        items.append(await _row_to_output(row, user_id=user_id))
    return WatchlistOutputsListResponse(
        items=items,
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(items),
        ),
    )


@router.get("/outputs/{output_id}", response_model=WatchlistOutput, summary="Get output metadata")
async def get_output(
    output_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    collections_db=Depends(get_collections_db_for_user),
):
    _output_policy.purge_expired_outputs(collections_db)
    try:
        row = collections_db.get_output_artifact(output_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="output_not_found") from exc
    metadata = _parse_output_metadata(row)
    if metadata.get("origin") != "watchlists":
        raise HTTPException(status_code=404, detail="output_not_found")
    user_id = resolve_user_id_for_request(
        current_user,
        as_int=True,
        error_status=500,
        invalid_detail="invalid user_id",
    )
    output = await _row_to_output(row, user_id=user_id)
    if output.expired:
        _output_policy.purge_expired_outputs(collections_db)
        raise HTTPException(status_code=404, detail="output_not_found")
    return output


@router.delete(
    "/outputs/{output_id}",
    response_model=WatchlistOutputDeleteResponse,
    summary="Soft-delete a watchlist output",
)
async def delete_output(
    output_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    collections_db=Depends(get_collections_db_for_user),
):
    _ = current_user
    try:
        row = collections_db.get_output_artifact(output_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="output_not_found") from exc
    metadata = _parse_output_metadata(row)
    if metadata.get("origin") != "watchlists":
        raise HTTPException(status_code=404, detail="output_not_found")
    ok = collections_db.delete_output_artifact(output_id, hard=False)
    if not ok:
        raise HTTPException(status_code=404, detail="output_not_found")
    restore_expires_at = (
        datetime.now(timezone.utc) + timedelta(seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS)
    ).isoformat()
    return WatchlistOutputDeleteResponse(
        success=True,
        output_id=int(output_id),
        restore_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
        restore_expires_at=restore_expires_at,
    )


@router.post(
    "/outputs/{output_id}/restore",
    response_model=WatchlistOutput,
    summary="Restore a soft-deleted watchlist output",
)
async def restore_output(
    output_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    collections_db=Depends(get_collections_db_for_user),
):
    try:
        row = collections_db.get_output_artifact(output_id, include_deleted=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="output_not_found") from exc
    metadata = _parse_output_metadata(row)
    if metadata.get("origin") != "watchlists":
        raise HTTPException(status_code=404, detail="output_not_found")
    ok = collections_db.restore_output_artifact(output_id)
    if not ok:
        raise HTTPException(status_code=404, detail="output_not_found")
    restored = collections_db.get_output_artifact(output_id)
    user_id = resolve_user_id_for_request(
        current_user,
        as_int=True,
        error_status=500,
        invalid_detail="invalid user_id",
    )
    resolved_user_id = int(user_id) if user_id is not None else None
    return await _row_to_output(restored, user_id=resolved_user_id)


@router.get(
    "/outputs/{output_id}/download",
    response_class=Response,
    responses={
        200: {
            "description": "Rendered watchlist output download.",
            "content": {
                "audio/mpeg": {},
                "text/html": {},
                "text/markdown": {},
            },
        },
    },
    summary="Download rendered output",
)
async def download_output(
    output_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    collections_db=Depends(get_collections_db_for_user),
):
    _output_policy.purge_expired_outputs(collections_db)
    try:
        row = collections_db.get_output_artifact(output_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="output_not_found") from exc
    metadata = _parse_output_metadata(row)
    if metadata.get("origin") != "watchlists":
        raise HTTPException(status_code=404, detail="output_not_found")
    user_id = resolve_user_id_for_request(
        current_user,
        as_int=True,
        error_status=500,
        invalid_detail="invalid user_id",
    )
    output = await _row_to_output(row, user_id=user_id)
    if output.expired:
        _output_policy.purge_expired_outputs(collections_db)
        raise HTTPException(status_code=404, detail="output_not_found")
    fmt = output.format or "md"
    filename = (output.title or f"watchlist-output-{output_id}").replace("/", "_")
    storage_name = output.storage_path
    if not storage_name:
        raise HTTPException(status_code=404, detail="output_file_missing")
    try:
        output_path = _resolve_output_path_for_user(user_id, storage_name)
    except HTTPException as exc:
        raise HTTPException(status_code=400, detail=exc.detail) from exc
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="output_file_missing")
    if fmt == "mp3":
        headers = {"Content-Disposition": f'attachment; filename="{filename}.mp3"'}
        # lgtm[py/path-injection] output_path is resolved by _resolve_output_path_for_user.
        return FileResponse(path=output_path, media_type="audio/mpeg", headers=headers)
    try:
        content = await run_in_threadpool(output_path.read_text, encoding="utf-8")
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        raise HTTPException(status_code=404, detail="output_file_missing") from exc
    if fmt == "html":
        headers = {"Content-Disposition": f'attachment; filename="{filename}.html"'}
        return HTMLResponse(content=content, headers=headers)
    headers = {"Content-Disposition": f'attachment; filename="{filename}.md"'}
    return PlainTextResponse(content=content, media_type="text/markdown", headers=headers)


def _get_watchlist_output_row_or_404(collections_db: Any, output_id: int) -> tuple[Any, dict[str, Any]]:
    try:
        row = collections_db.get_output_artifact(output_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="output_not_found") from exc
    metadata = _parse_output_metadata(row)
    if metadata.get("origin") != "watchlists":
        raise HTTPException(status_code=404, detail="output_not_found")
    return row, metadata


async def _load_output_report_evidence_payload(
    *,
    user_id: int,
    output_id: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    snapshot_path = metadata.get("report_snapshot_path")
    if not snapshot_path:
        return {
            "output_id": output_id,
            "immutable_snapshot": False,
            "snapshot": None,
            "readiness": build_legacy_live_only_readiness(),
        }
    try:
        snapshot = await _load_report_snapshot_for_user(user_id, str(snapshot_path))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="report_snapshot_missing") from exc
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS as exc:
        logger.warning(f"watchlists report snapshot load failed for output {output_id}: {exc}")
        raise HTTPException(status_code=404, detail="report_snapshot_missing") from exc
    snapshot["output_id"] = int(snapshot.get("output_id") or output_id)
    readiness = snapshot.get("readiness")
    if not isinstance(readiness, dict):
        readiness = metadata.get("report_readiness") if isinstance(metadata.get("report_readiness"), dict) else None
    if not isinstance(readiness, dict):
        readiness = build_legacy_live_only_readiness()
    return {
        "output_id": output_id,
        "immutable_snapshot": True,
        "snapshot": snapshot,
        "readiness": readiness,
    }


@router.get(
    "/outputs/{output_id}/evidence",
    response_model=WatchlistOutputEvidenceResponse,
    summary="Get immutable report evidence for a Watchlists output",
    dependencies=[Depends(rbac_rate_limit("watchlists.outputs"))],
)
async def get_output_evidence(
    output_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    collections_db: CollectionsDatabase = Depends(get_collections_db_for_user),
) -> dict[str, Any]:
    _output_policy.purge_expired_outputs(collections_db)
    row, metadata = _get_watchlist_output_row_or_404(collections_db, output_id)
    output = await _row_to_output(row)
    if output.expired:
        _output_policy.purge_expired_outputs(collections_db)
        raise HTTPException(status_code=404, detail="output_not_found")
    user_id = resolve_user_id_for_request(
        current_user,
        as_int=True,
        error_status=500,
        invalid_detail="invalid user_id",
    )
    return await _load_output_report_evidence_payload(user_id=user_id, output_id=output_id, metadata=metadata)


@router.get(
    "/outputs/{output_id}/readiness",
    response_model=WatchlistReportReadiness,
    summary="Get report readiness for a Watchlists output",
    dependencies=[Depends(rbac_rate_limit("watchlists.outputs"))],
)
async def get_output_readiness(
    output_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    collections_db: CollectionsDatabase = Depends(get_collections_db_for_user),
) -> dict[str, Any]:
    _output_policy.purge_expired_outputs(collections_db)
    row, metadata = _get_watchlist_output_row_or_404(collections_db, output_id)
    output = await _row_to_output(row)
    if output.expired:
        _output_policy.purge_expired_outputs(collections_db)
        raise HTTPException(status_code=404, detail="output_not_found")
    user_id = resolve_user_id_for_request(
        current_user,
        as_int=True,
        error_status=500,
        invalid_detail="invalid user_id",
    )
    payload = await _load_output_report_evidence_payload(user_id=user_id, output_id=output_id, metadata=metadata)
    return payload["readiness"]


# --------------------
# Templates
# --------------------
def _template_owner(current_user: User) -> int:
    """Normalize the authenticated principal for HTTP and scheduled store parity."""
    owner = resolve_user_id_for_request(current_user, as_int=True, error_status=403)
    if not isinstance(owner, int) or owner <= 0:
        raise HTTPException(status_code=403, detail="invalid_template_owner")
    return owner


def _load_owned_template(current_user: User, template_name: str, version: int | None) -> template_store.TemplateRecord:
    """Apply the same owner and revision lookup for rendering and direct reads."""
    if not _TEMPLATE_NAME_RE.fullmatch(template_name):
        raise HTTPException(status_code=400, detail="invalid_template_name")
    try:
        return template_store.load_template(template_name, version=version, owner_id=_template_owner(current_user))
    except template_store.TemplateNotFoundError:
        raise HTTPException(status_code=404, detail="template_not_found") from None
    except template_store.TemplateVersionNotFoundError:
        raise HTTPException(status_code=404, detail="template_version_not_found") from None
    except TemplateValidationError as exc:
        raise HTTPException(status_code=400, detail="invalid_template_name") from exc


@router.get("/templates", response_model=WatchlistTemplateListResponse, summary="List available templates")
async def list_templates(
    current_user: User = Depends(get_request_user),
):
    records = template_store.list_templates(owner_id=_template_owner(current_user))
    items = [
        WatchlistTemplateSummary(
            name=rec.name,
            format=rec.format,
            description=rec.description,
            updated_at=rec.updated_at,
            version=rec.version,
            history_count=rec.history_count,
            composer_ast=rec.composer_ast,
            composer_schema_version=rec.composer_schema_version,
            composer_sync_hash=rec.composer_sync_hash,
            composer_sync_status=rec.composer_sync_status,
            is_published=bool(getattr(rec, "is_published", False)),
            read_only=bool(getattr(rec, "read_only", False)),
        )
        for rec in records
    ]
    return WatchlistTemplateListResponse(items=items)


@router.post(
    "/templates/validate",
    response_model=TemplateValidationResult,
    summary="Validate Jinja2 template syntax",
    dependencies=[Depends(rbac_rate_limit("watchlists.run"))],
)
async def validate_template(
    payload: TemplateValidateRequest,
    current_user: User = Depends(get_request_user),
) -> TemplateValidationResult:
    """Validate a Jinja2 template for syntax errors without rendering."""
    from jinja2 import TemplateSyntaxError
    from jinja2.sandbox import SandboxedEnvironment

    errors: list[dict[str, Any]] = []
    try:
        env = SandboxedEnvironment(autoescape=True, enable_async=False)
        normalized = _normalize_template_syntax(payload.content)
        env.parse(normalized)
    except TemplateSyntaxError as exc:
        errors.append(
            {
                "line": exc.lineno,
                "column": None,
                "message": str(exc.message) if hasattr(exc, "message") else str(exc),
            }
        )
    except Exception as exc:
        logger.warning(f"Template validation unexpected error: {exc}")
        errors.append(
            {
                "line": None,
                "column": None,
                "message": "Template validation failed due to an internal error",
            }
        )

    return TemplateValidationResult(
        valid=len(errors) == 0,
        errors=[TemplateValidationErrorItem(**e) for e in errors],
    )


@router.post(
    "/templates/preview",
    response_model=TemplatePreviewResponse,
    summary="Preview a template rendered against real run data",
    dependencies=[Depends(rbac_rate_limit("watchlists.run"))],
)
async def preview_template(
    payload: TemplatePreviewRequest,
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
    collections_db=Depends(get_collections_db_for_user),
) -> TemplatePreviewResponse:
    """Render a template against real run data for live preview."""
    try:
        run = db.get_run(payload.run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    try:
        job = db.get_job(run.job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None

    items_raw, _ = db.list_items(run_id=payload.run_id, status="ingested", limit=1000, offset=0)
    if not items_raw:
        raise HTTPException(status_code=400, detail="no_items_available")

    item_models = [_row_to_scraped_item(it) for it in items_raw]
    title = getattr(job, "name", None) or f"Job-{job.id}"
    context = _build_output_context(title, job, run, item_models)
    context_keys = sorted(context.keys())

    warnings: list[str] = []
    try:
        rendered = _render_template_with_context(payload.content, context)
    except _WATCHLISTS_NONCRITICAL_EXCEPTIONS:
        warnings.append("Template rendering failed")
        rendered = ""

    return TemplatePreviewResponse(
        rendered=rendered,
        context_keys=context_keys,
        warnings=warnings,
    )


@router.post(
    "/templates/compose/section",
    response_model=TemplateComposerSectionResponse,
    summary="Generate draft content for a composer section (manual preview mode)",
    dependencies=[Depends(rbac_rate_limit("watchlists.run"))],
)
async def compose_template_section(
    payload: TemplateComposerSectionRequest,
    current_user: User = Depends(get_request_user),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> TemplateComposerSectionResponse:
    """Build deterministic section draft text from run context for manual authoring."""
    try:
        run = db.get_run(payload.run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None
    try:
        job = db.get_job(run.job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="job_not_found") from None

    items_raw, _ = db.list_items(run_id=payload.run_id, status="ingested", limit=1000, offset=0)
    item_models = [_row_to_scraped_item(it) for it in items_raw]
    title = getattr(job, "name", None) or f"Job-{job.id}"
    context = _build_output_context(title, job, run, item_models)
    context_items = list(context.get("items") or [])

    length_limits = {"short": 3, "medium": 5, "long": 8}
    selected_items = context_items[: length_limits.get(payload.length_target, 5)]

    warnings: list[str] = []
    if not selected_items:
        warnings.append("No ingested items available for this run")

    style = (payload.style or "").strip()
    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=422, detail="invalid_prompt")
    lines: list[str] = []
    if style:
        lines.append(f"Style: {style}")
        lines.append("")
    lines.append(prompt)
    lines.append("")
    if selected_items:
        for item in selected_items:
            raw_title = str(item.get("title") or "Untitled")
            raw_summary = str(item.get("summary") or "").strip()
            if raw_summary:
                snippet = re.sub(r"\s+", " ", raw_summary)[:240]
                lines.append(f"- {raw_title}: {snippet}")
            else:
                lines.append(f"- {raw_title}")
    else:
        lines.append("No items were available to draft from.")

    content = "\n".join(lines).strip()
    diagnostics: dict[str, Any] = {
        "run_id": payload.run_id,
        "block_id": payload.block_id,
        "input_scope": payload.input_scope,
        "length_target": payload.length_target,
        "item_count": len(context_items),
        "selected_item_count": len(selected_items),
        "generation_mode": "manual_preview_stub",
    }
    if style:
        diagnostics["style"] = style

    return TemplateComposerSectionResponse(
        block_id=payload.block_id,
        content=content,
        warnings=warnings,
        diagnostics=diagnostics,
    )


@router.post(
    "/templates/compose/flow-check",
    response_model=TemplateComposerFlowCheckResponse,
    summary="Check section-to-section flow and return suggestions (manual preview mode)",
    dependencies=[Depends(rbac_rate_limit("watchlists.run"))],
)
async def compose_template_flow_check(
    payload: TemplateComposerFlowCheckRequest,
    current_user: User = Depends(get_request_user),
    db: WatchlistsDatabase = Depends(get_watchlists_db_for_user),
) -> TemplateComposerFlowCheckResponse:
    """Return flow issues and suggested revisions without persisting changes."""
    try:
        db.get_run(payload.run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="run_not_found") from None

    original_sections: list[TemplateComposerFlowSection] = []
    revised_sections: list[TemplateComposerFlowSection] = []
    issues: list[TemplateComposerFlowIssue] = []

    for index, section in enumerate(payload.sections):
        section_id = section.id.strip()
        if not section_id:
            raise HTTPException(status_code=422, detail="invalid_section_id")
        text = section.content.strip()
        original_sections.append(TemplateComposerFlowSection(id=section_id, content=text))

        if not text:
            issues.append(
                TemplateComposerFlowIssue(
                    section_id=section_id,
                    severity="warning",
                    message="Section is empty",
                )
            )
            revised_sections.append(TemplateComposerFlowSection(id=section_id, content=text))
            continue

        revised_text = text
        is_markdown_header = bool(re.match(r"^\s{0,3}#{1,6}\s", text))
        if text[-1] not in ".!?" and not is_markdown_header:
            revised_text = f"{text}."
            issues.append(
                TemplateComposerFlowIssue(
                    section_id=section_id,
                    severity="info",
                    message="Consider ending the section with terminal punctuation for smoother transitions",
                )
            )

        if index > 0:
            prev = original_sections[index - 1].content.strip().lower()
            curr = text.lower()
            if prev and curr and prev == curr:
                issues.append(
                    TemplateComposerFlowIssue(
                        section_id=section_id,
                        severity="warning",
                        message="Section content duplicates the previous section",
                    )
                )

        revised_sections.append(TemplateComposerFlowSection(id=section_id, content=revised_text))

    if len(original_sections) < 2:
        issues.append(
            TemplateComposerFlowIssue(
                section_id=None,
                severity="info",
                message="Add at least two sections to evaluate cross-section flow",
            )
        )

    original_text = "\n\n".join(f"[{sec.id}]\n{sec.content}" for sec in original_sections)
    revised_text = "\n\n".join(f"[{sec.id}]\n{sec.content}" for sec in revised_sections)
    diff = "\n".join(
        difflib.unified_diff(
            original_text.splitlines(),
            revised_text.splitlines(),
            fromfile="original",
            tofile="suggested",
            lineterm="",
        )
    )
    if len(diff) > TEMPLATE_COMPOSER_FLOW_MAX_DIFF_CHARS:
        diff = (
            f"{diff[:TEMPLATE_COMPOSER_FLOW_MAX_DIFF_CHARS].rstrip()}\n" "... [flow-check diff truncated due to size]"
        )
        issues.append(
            TemplateComposerFlowIssue(
                section_id=None,
                severity="info",
                message="Flow-check diff was truncated due to size limits",
            )
        )

    return TemplateComposerFlowCheckResponse(
        mode=payload.mode,
        issues=issues,
        diff=diff,
        sections=revised_sections if payload.mode == "auto_apply" else original_sections,
    )


@router.get(
    "/templates/{template_name}/versions",
    response_model=WatchlistTemplateVersionsResponse,
    summary="List a template's versions",
)
async def list_template_versions(
    template_name: str,
    current_user: User = Depends(get_request_user),
):
    if not _TEMPLATE_NAME_RE.fullmatch(template_name):
        raise HTTPException(status_code=400, detail="invalid_template_name")
    try:
        versions = template_store.list_template_versions(template_name, owner_id=_template_owner(current_user))
    except template_store.TemplateNotFoundError:
        raise HTTPException(status_code=404, detail="template_not_found") from None
    return WatchlistTemplateVersionsResponse(
        items=[
            WatchlistTemplateVersionSummary(
                version=item.version,
                format=item.format,  # type: ignore[arg-type]
                description=item.description,
                updated_at=item.updated_at,
                is_current=item.is_current,
            )
            for item in versions
        ]
    )


@router.get("/templates/{template_name}", response_model=WatchlistTemplateDetail, summary="Fetch a template")
async def get_template(
    template_name: str,
    version: int | None = Query(None, ge=1, description="Optional historical version to load"),
    current_user: User = Depends(get_request_user),
):
    record = _load_owned_template(current_user, template_name, version)
    return WatchlistTemplateDetail(
        name=record.name,
        format=record.format,
        description=record.description,
        updated_at=record.updated_at,
        content=record.content,
        version=record.version,
        history_count=record.history_count,
        available_versions=record.available_versions or [record.version],
        composer_ast=record.composer_ast,
        composer_schema_version=record.composer_schema_version,
        composer_sync_hash=record.composer_sync_hash,
        composer_sync_status=record.composer_sync_status,
        is_published=bool(getattr(record, "is_published", False)),
        read_only=bool(getattr(record, "read_only", False)),
    )


@router.post(
    "/templates",
    response_model=WatchlistTemplateDetail,
    summary="Create or update a template",
    responses={400: {"model": WatchlistTemplateValidationErrorResponse}},
)
async def create_template(
    payload: WatchlistTemplateCreateRequest,
    current_user: User = Depends(get_request_user),
):
    try:
        record = template_store.save_template(
            owner_id=_template_owner(current_user),
            name=payload.name,
            fmt=payload.format,
            content=payload.content,
            description=payload.description,
            overwrite=payload.overwrite,
            composer_ast=payload.composer_ast,
            composer_schema_version=payload.composer_schema_version,
            composer_sync_hash=payload.composer_sync_hash,
            composer_sync_status=payload.composer_sync_status,
        )
    except TemplateValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "template_validation_error", "message": str(exc)},
        ) from exc
    except template_store.PublishedTemplateError:
        raise HTTPException(status_code=403, detail="published_template_read_only") from None
    except template_store.TemplateExistsError:
        raise HTTPException(status_code=409, detail="template_exists") from None
    return WatchlistTemplateDetail(
        name=record.name,
        format=record.format,
        description=record.description,
        updated_at=record.updated_at,
        content=record.content,
        version=record.version,
        history_count=record.history_count,
        available_versions=record.available_versions or [record.version],
        composer_ast=record.composer_ast,
        composer_schema_version=record.composer_schema_version,
        composer_sync_hash=record.composer_sync_hash,
        composer_sync_status=record.composer_sync_status,
        is_published=bool(getattr(record, "is_published", False)),
        read_only=bool(getattr(record, "read_only", False)),
    )


@router.delete("/templates/{template_name}", summary="Delete a template")
async def delete_template(
    template_name: str,
    current_user: User = Depends(get_request_user),
):
    if not _TEMPLATE_NAME_RE.fullmatch(template_name):
        raise HTTPException(status_code=400, detail="invalid_template_name")
    try:
        template_store.delete_template(template_name, owner_id=_template_owner(current_user))
    except template_store.PublishedTemplateError:
        raise HTTPException(status_code=403, detail="published_template_read_only") from None
    except template_store.TemplateNotFoundError:
        raise HTTPException(status_code=404, detail="template_not_found") from None
    return {"deleted": True}


@router.get(
    "/alerts",
    response_model=WatchlistContentAlertList,
    summary="List content alerts across all Watchlists",
)
async def list_all_content_alerts(
    watchlist_id: int | None = Query(None, ge=1),
    status_filter: str | None = Query(None, alias="status"),
    severity: str | None = Query(None),
    rule_id: int | None = Query(None, ge=1),
    source_id: int | None = Query(None, ge=1),
    item_id: int | None = Query(None, ge=1, description="Filter alerts by scraped item ID"),
    q: str | None = Query(
        None,
        min_length=1,
        max_length=200,
        description="Search alert title, snippet, matched text, or evidence",
    ),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        limit = size
        offset = (page - 1) * limit
        rows, total = db.list_content_alerts(
            watchlist_id,
            status=status_filter,
            severity=severity,
            rule_id=rule_id,
            source_id=source_id,
            item_id=item_id,
            q=q,
            limit=limit,
            offset=offset,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return WatchlistContentAlertList(
        items=[_content_alert_response_from_row(row) for row in rows],
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(rows),
        ),
    )


@router.get(
    "/{watchlist_id}/content-alert-rules",
    response_model=WatchlistContentAlertRuleList,
    summary="List content alert rules for a Watchlist",
)
async def list_content_alert_rules(
    watchlist_id: int = Path(..., ge=1),
    enabled: bool | None = Query(None),
    kind: str | None = Query(None, description="Filter rules by rule_kind"),
    severity: str | None = Query(None, description="Filter rules by severity"),
    q: str | None = Query(None, min_length=1, max_length=200, description="Search rules by name or pattern"),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        limit = size
        offset = (page - 1) * limit
        rows, total = db.list_content_alert_rules(
            watchlist_id,
            enabled=enabled,
            rule_kind=kind,
            severity=severity,
            q=q,
            limit=limit,
            offset=offset,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return WatchlistContentAlertRuleList(
        items=[_content_alert_rule_response_from_row(row) for row in rows],
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(rows),
        ),
    )


@router.post(
    "/{watchlist_id}/content-alert-rules/preview",
    response_model=WatchlistContentAlertPreview,
    summary="Test a draft against up to 50 recent ingested items without sending notifications",
)
def preview_content_alert_rule(
    watchlist_id: int = Path(..., ge=1),
    payload: WatchlistContentAlertRuleCreate = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    """Run synchronous database reads and matching in FastAPI's thread pool."""
    from tldw_Server_API.app.core.Watchlists.content_alerts import preview_content_alert_rule as preview

    _ensure_watchlist_exists(db, watchlist_id)
    try:
        return preview(
            db, watchlist_id=watchlist_id, rule_kind=payload.rule_kind, match_mode=payload.match_mode,
            pattern=payload.pattern, source_constraints=payload.source_constraints,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{watchlist_id}/content-alert-rules",
    response_model=WatchlistContentAlertRule,
    status_code=status.HTTP_201_CREATED,
    summary="Create a content alert rule for a Watchlist",
)
async def create_content_alert_rule(
    watchlist_id: int = Path(..., ge=1),
    payload: WatchlistContentAlertRuleCreate = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        row = db.create_content_alert_rule(
            watchlist_id=watchlist_id,
            name=payload.name,
            rule_kind=payload.rule_kind,
            match_mode=payload.match_mode,
            pattern=payload.pattern,
            severity=payload.severity,
            enabled=payload.enabled,
            classification=payload.classification,
            descriptor=payload.descriptor,
            entity_type=payload.entity_type,
            source_constraints=payload.source_constraints,
            metadata=payload.metadata,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _content_alert_rule_response_from_row(row)


@router.patch(
    "/{watchlist_id}/content-alert-rules/{rule_id}",
    response_model=WatchlistContentAlertRule,
    summary="Update a Watchlist content alert rule",
)
async def update_content_alert_rule(
    watchlist_id: int = Path(..., ge=1),
    rule_id: int = Path(..., ge=1),
    payload: WatchlistContentAlertRuleUpdate = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        row = db.update_content_alert_rule(
            rule_id,
            watchlist_id=watchlist_id,
            fields=payload.model_dump(exclude_unset=True),
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="content_alert_rule_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _content_alert_rule_response_from_row(row)


@router.delete(
    "/{watchlist_id}/content-alert-rules/{rule_id}",
    summary="Delete a Watchlist content alert rule",
)
async def delete_content_alert_rule(
    watchlist_id: int = Path(..., ge=1),
    rule_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        db.get_watchlist(watchlist_id)
        deleted = db.delete_content_alert_rule(rule_id, watchlist_id=watchlist_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    if not deleted:
        raise HTTPException(status_code=404, detail="content_alert_rule_not_found")
    return {"deleted": True}


@router.get(
    "/{watchlist_id}/alerts",
    response_model=WatchlistContentAlertList,
    summary="List content alerts for a Watchlist",
)
async def list_content_alerts(
    watchlist_id: int = Path(..., ge=1),
    status_filter: str | None = Query(None, alias="status"),
    severity: str | None = Query(None),
    rule_id: int | None = Query(None, ge=1),
    source_id: int | None = Query(None, ge=1),
    item_id: int | None = Query(None, ge=1, description="Filter alerts by scraped item ID"),
    q: str | None = Query(
        None,
        min_length=1,
        max_length=200,
        description="Search alert title, snippet, matched text, or evidence",
    ),
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        limit = size
        offset = (page - 1) * limit
        rows, total = db.list_content_alerts(
            watchlist_id,
            status=status_filter,
            severity=severity,
            rule_id=rule_id,
            source_id=source_id,
            item_id=item_id,
            q=q,
            limit=limit,
            offset=offset,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return WatchlistContentAlertList(
        items=[_content_alert_response_from_row(row) for row in rows],
        total=total,
        pagination=build_offset_pagination_meta(
            total=total,
            offset=offset,
            limit=limit,
            count=len(rows),
        ),
    )


@router.post(
    "/{watchlist_id}/alerts/mark-all-read",
    response_model=WatchlistContentAlertMarkAllReadResponse,
    summary="Mark all matching unread content alerts in a Watchlist as read",
)
async def mark_all_content_alerts_read(
    watchlist_id: int = Path(..., ge=1),
    payload: WatchlistContentAlertMarkAllReadRequest | None = Body(default=None),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    req = payload or WatchlistContentAlertMarkAllReadRequest()
    try:
        updated = db.mark_all_content_alerts_read(
            watchlist_id,
            severity=req.severity,
            rule_id=req.rule_id,
            source_id=req.source_id,
            q=req.q,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return WatchlistContentAlertMarkAllReadResponse(updated=updated)


@router.get(
    "/{watchlist_id}/alerts/{alert_id}",
    response_model=WatchlistContentAlert,
    summary="Get a Watchlist content alert",
)
async def get_content_alert(
    watchlist_id: int = Path(..., ge=1),
    alert_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        row = db.get_content_alert(alert_id, watchlist_id=watchlist_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="content_alert_not_found") from None
    return _content_alert_response_from_row(row)


@router.patch(
    "/{watchlist_id}/alerts/{alert_id}",
    response_model=WatchlistContentAlert,
    summary="Update a Watchlist content alert review state",
)
async def update_content_alert(
    watchlist_id: int = Path(..., ge=1),
    alert_id: int = Path(..., ge=1),
    payload: WatchlistContentAlertUpdate = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        row = db.update_content_alert(
            alert_id,
            watchlist_id=watchlist_id,
            fields=payload.model_dump(exclude_unset=True),
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="content_alert_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _content_alert_response_from_row(row)


@router.get("/{watchlist_id}", response_model=WatchlistContainer, summary="Get Watchlist")
async def get_watchlist(
    watchlist_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        row = db.get_watchlist(watchlist_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    return _watchlist_response_from_row(row)


@router.patch("/{watchlist_id}", response_model=WatchlistContainer, summary="Update Watchlist")
async def update_watchlist(
    watchlist_id: int = Path(..., ge=1),
    payload: WatchlistUpdateRequest = Body(...),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        row = db.update_watchlist(watchlist_id, payload.model_dump(exclude_unset=True))
    except KeyError:
        raise HTTPException(status_code=404, detail="watchlist_not_found") from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _watchlist_response_from_row(row)


@router.delete("/{watchlist_id}", response_model=WatchlistDeleteResponse, summary="Delete Watchlist")
async def delete_watchlist(
    watchlist_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    ok, restore_expires_at = db.delete_watchlist(
        watchlist_id,
        restore_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
    )
    if not ok or not restore_expires_at:
        raise HTTPException(status_code=404, detail="watchlist_not_found")
    return WatchlistDeleteResponse(
        success=True,
        watchlist_id=int(watchlist_id),
        restore_window_seconds=WATCHLISTS_DELETE_RESTORE_WINDOW_SECONDS,
        restore_expires_at=restore_expires_at,
    )


@router.post("/{watchlist_id}/restore", response_model=WatchlistContainer, summary="Restore deleted Watchlist")
async def restore_watchlist(
    watchlist_id: int = Path(..., ge=1),
    current_user: User = Depends(get_request_user),
    db=Depends(get_watchlists_db_for_user),
):
    _ = current_user
    try:
        row = db.restore_watchlist(watchlist_id)
    except KeyError as exc:
        code = str(exc.args[0]) if exc.args else "watchlist_not_found"
        if code == "watchlist_restore_expired":
            raise HTTPException(status_code=410, detail=code) from None
        raise HTTPException(status_code=404, detail=code) from None
    return _watchlist_response_from_row(row)
