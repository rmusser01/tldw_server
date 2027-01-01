/**
 * Watchlists API service layer
 * Provides typed access to tldw_server2 /api/v1/watchlists endpoints
 */

import { getWatchlistsAccountGeneration } from "@/services/watchlists-account-boundary"
import { bgRequest, bgUpload } from "@/services/background-proxy"
import type { ClientPathRuntimeWithQuery } from "@/services/tldw/openapi-guard"
import { getTldwTTSSelection } from "@/services/tts"
import type {
  ClaimCluster,
  JobPreviewResult,
  PaginatedResponse,
  RunDetailResponse,
  ScrapedItem,
  ScrapedItemAlertFilterParams,
  ScrapedItemBatchDeleteRequest,
  ScrapedItemBatchDeleteResponse,
  ScrapedItemBatchUpdateRequest,
  ScrapedItemBatchUpdateResponse,
  ScrapedItemDeleteResponse,
  ScrapedItemRestoreResponse,
  ScrapedItemSortMode,
  ScrapedItemSmartCounts,
  ScrapedItemUpdate,
  SourceSeenResetResponse,
  SourceSeenStats,
  SourcesCheckNowResponse,
  SourcesBulkCreateResponse,
  SourcesImportResponse,
  StarterListApplyRequest,
  StarterListApplyResponse,
  StarterListsResponse,
  WatchlistClusterSubscription,
  WatchlistDeleteResponse,
  WatchlistDomain,
  WatchlistFilter,
  WatchlistFiltersPayload,
  WatchlistGroup,
  WatchlistGroupCreate,
  WatchlistsOnboardingTelemetryPayload,
  WatchlistsOnboardingTelemetryResponse,
  WatchlistsOverviewApiSummary,
  WatchlistsIaExperimentTelemetryPayload,
  WatchlistsIaExperimentTelemetryResponse,
  WatchlistContainer,
  WatchlistContentAlert,
  WatchlistContentAlertMarkAllReadRequest,
  WatchlistContentAlertMarkAllReadResponse,
  WatchlistContentAlertRule,
  WatchlistContentAlertRuleCreate,
  WatchlistContentAlertRuleKind,
  WatchlistContentAlertRuleUpdate,
  WatchlistContentAlertSeverity,
  WatchlistContentAlertStatus,
  WatchlistContentAlertUpdate,
  WatchlistCreate,
  WatchlistBriefingProjection,
  WatchlistBriefingRetryStage,
  WatchlistItemSavedView,
  WatchlistItemSavedViewCreate,
  WatchlistItemSavedViewUpdate,
  WatchlistJob,
  WatchlistJobCreate,
  WatchlistJobUpdate,
  WatchlistOutput,
  WatchlistOutputCreate,
  WatchlistOutputDeleteResponse,
  WatchlistOutputEvidenceResponse,
  WatchlistOutputPreset,
  WatchlistOutputPresetApplyRequest,
  WatchlistOutputPresetApplyResponse,
  WatchlistOutputPresetCreate,
  WatchlistOutputPresetUpdate,
  WatchlistReportReadiness,
  WatchlistRun,
  WatchlistRunAudioStatus,
  WatchlistRunDiagnostics,
  WatchlistRunStageRetryResponse,
  WatchlistSchedulePreviewRequest,
  WatchlistSchedulePreviewResponse,
  WatchlistSettings,
  WatchlistSource,
  WatchlistSourceHealthFilter,
  WatchlistSourcesListResponse,
  WatchlistSourceWriteResult,
  WatchlistSourceCreate,
  WatchlistSourceUpdate,
  WatchlistTag,
  WatchlistTemplate,
  WatchlistTemplateCreate,
  WatchlistTemplateVersionSummary,
  WatchlistUpdate,
  WebSubStatus,
  WebSubUnsubscribeResponse
} from "@/types/watchlists"

export type {
  WatchlistDeleteResponse,
  WatchlistsOverviewApiSummary,
  WebSubStatus,
  WebSubUnsubscribeResponse
}

// Helper to build query string (supports array params)
const buildQuery = (params?: Record<string, unknown> | object | null): string => {
  if (!params) return ""
  const query = new URLSearchParams()
  Object.entries(params as Record<string, unknown>).forEach(([key, value]) => {
    if (value == null) return
    if (Array.isArray(value)) {
      value.forEach((entry) => {
        if (entry != null) query.append(key, String(entry))
      })
      return
    }
    query.set(key, String(value))
  })
  const str = query.toString()
  return str ? `?${str}` : ""
}

// ─────────────────────────────────────────────────────────────────────────────
// Watchlists API
// ─────────────────────────────────────────────────────────────────────────────

export interface FetchWatchlistsParams {
  status?: string
  include_deleted?: boolean
  include_summary?: boolean
  page?: number
  size?: number
}

export const fetchWatchlists = async (
  params?: FetchWatchlistsParams,
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistContainer>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistContainer>>({
    path: `/api/v1/watchlists${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const fetchWatchlistsOverviewSummary = async (
  params?: { watchlist_id?: number },
  signal?: AbortSignal
): Promise<WatchlistsOverviewApiSummary> => {
  const qs = buildQuery(params || {})
  return bgRequest<WatchlistsOverviewApiSummary>({
    path: `/api/v1/watchlists/overview${qs}` as ClientPathRuntimeWithQuery,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlist = async (watchlistId: number, signal?: AbortSignal): Promise<WatchlistContainer> => {
  return bgRequest<WatchlistContainer>({
    path: `/api/v1/watchlists/${watchlistId}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const createWatchlist = async (
  watchlist: WatchlistCreate
): Promise<WatchlistContainer> => {
  return bgRequest<WatchlistContainer>({
    path: "/api/v1/watchlists",
    method: "POST",
    body: watchlist
  })
}

export const updateWatchlist = async (
  watchlistId: number,
  updates: WatchlistUpdate
): Promise<WatchlistContainer> => {
  return bgRequest<WatchlistContainer>({
    path: `/api/v1/watchlists/${watchlistId}` as any,
    method: "PATCH",
    body: updates
  })
}

export interface FetchSourcesParams {
  /** Admin-only: inspect another user's data (backend-gated). */
  target_user_id?: number
  q?: string
  tags?: string[]
  groups?: number[]
  source_type?: string
  type?: string
  health_status?: WatchlistSourceHealthFilter
  watchlist_id?: number
  page?: number
  size?: number
}

export interface ReversibleDeleteResponse {
  success: boolean
  restore_window_seconds: number
  restore_expires_at: string
}

export interface SourceDeleteResponse extends ReversibleDeleteResponse {
  source_id: number
}

export const deleteWatchlist = async (
  watchlistId: number
): Promise<WatchlistDeleteResponse> => {
  return bgRequest<WatchlistDeleteResponse>({
    path: `/api/v1/watchlists/${watchlistId}` as any,
    method: "DELETE"
  })
}

export const restoreWatchlist = async (
  watchlistId: number
): Promise<WatchlistContainer> => {
  return bgRequest<WatchlistContainer>({
    path: `/api/v1/watchlists/${watchlistId}/restore` as any,
    method: "POST"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Curated Starter Lists API
// ─────────────────────────────────────────────────────────────────────────────

export interface FetchStarterListsParams {
  domain?: WatchlistDomain
  q?: string
  watchlist_id?: number
}

export const fetchWatchlistStarterLists = async (
  params?: FetchStarterListsParams,
  signal?: AbortSignal
): Promise<StarterListsResponse> => {
  const qs = buildQuery(params || {})
  const path: ClientPathRuntimeWithQuery = qs
    ? `/api/v1/watchlists/starter-lists?${qs.slice(1)}`
    : "/api/v1/watchlists/starter-lists"
  return bgRequest<StarterListsResponse>({
    path,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const applyWatchlistStarterList = async (
  packId: string,
  payload: StarterListApplyRequest
): Promise<StarterListApplyResponse> => {
  const path: ClientPathRuntimeWithQuery = `/api/v1/watchlists/starter-lists/${encodeURIComponent(packId)}/apply`
  return bgRequest<StarterListApplyResponse>({
    path,
    method: "POST",
    body: payload
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Content Alerts API
// ─────────────────────────────────────────────────────────────────────────────

export interface FetchContentAlertRulesParams {
  enabled?: boolean
  kind?: WatchlistContentAlertRuleKind
  severity?: WatchlistContentAlertSeverity
  q?: string
  page?: number
  size?: number
}

export interface FetchContentAlertsParams {
  status?: WatchlistContentAlertStatus
  severity?: WatchlistContentAlertSeverity
  rule_id?: number
  source_id?: number
  item_id?: number
  q?: string
  page?: number
  size?: number
}

export interface ContentAlertRuleDeleteResponse {
  deleted: boolean
}

export const fetchWatchlistContentAlertRules = async (
  watchlistId: number,
  params?: FetchContentAlertRulesParams,
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistContentAlertRule>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistContentAlertRule>>({
    path: `/api/v1/watchlists/${watchlistId}/content-alert-rules${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const createWatchlistContentAlertRule = async (
  watchlistId: number,
  rule: WatchlistContentAlertRuleCreate
): Promise<WatchlistContentAlertRule> => {
  return bgRequest<WatchlistContentAlertRule>({
    path: `/api/v1/watchlists/${watchlistId}/content-alert-rules` as any,
    method: "POST",
    body: rule
  })
}

export const updateWatchlistContentAlertRule = async (
  watchlistId: number,
  ruleId: number,
  updates: WatchlistContentAlertRuleUpdate
): Promise<WatchlistContentAlertRule> => {
  return bgRequest<WatchlistContentAlertRule>({
    path: `/api/v1/watchlists/${watchlistId}/content-alert-rules/${ruleId}` as any,
    method: "PATCH",
    body: updates
  })
}

export const deleteWatchlistContentAlertRule = async (
  watchlistId: number,
  ruleId: number
): Promise<ContentAlertRuleDeleteResponse> => {
  return bgRequest<ContentAlertRuleDeleteResponse>({
    path: `/api/v1/watchlists/${watchlistId}/content-alert-rules/${ruleId}` as any,
    method: "DELETE"
  })
}

export const fetchWatchlistContentAlerts = async (
  watchlistId: number,
  params?: FetchContentAlertsParams,
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistContentAlert>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistContentAlert>>({
    path: `/api/v1/watchlists/${watchlistId}/alerts${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const fetchAllWatchlistContentAlerts = async (
  params?: FetchContentAlertsParams & { watchlist_id?: number },
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistContentAlert>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistContentAlert>>({
    path: `/api/v1/watchlists/alerts${qs}` as ClientPathRuntimeWithQuery,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const markAllWatchlistContentAlertsRead = async (
  watchlistId: number,
  payload?: WatchlistContentAlertMarkAllReadRequest
): Promise<WatchlistContentAlertMarkAllReadResponse> => {
  return bgRequest<WatchlistContentAlertMarkAllReadResponse>({
    path: `/api/v1/watchlists/${watchlistId}/alerts/mark-all-read` as ClientPathRuntimeWithQuery,
    method: "POST",
    body: payload || {}
  })
}

export const getWatchlistContentAlert = async (
  watchlistId: number,
  alertId: number
): Promise<WatchlistContentAlert> => {
  return bgRequest<WatchlistContentAlert>({
    path: `/api/v1/watchlists/${watchlistId}/alerts/${alertId}` as any,
    method: "GET"
  })
}

export const updateWatchlistContentAlert = async (
  watchlistId: number,
  alertId: number,
  updates: WatchlistContentAlertUpdate
): Promise<WatchlistContentAlert> => {
  return bgRequest<WatchlistContentAlert>({
    path: `/api/v1/watchlists/${watchlistId}/alerts/${alertId}` as any,
    method: "PATCH",
    body: updates
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Sources API
// ─────────────────────────────────────────────────────────────────────────────

export const fetchWatchlistSources = async (
  params?: FetchSourcesParams,
  signal?: AbortSignal
): Promise<WatchlistSourcesListResponse> => {
  const queryParams: Record<string, unknown> = { ...(params || {}) }
  if (queryParams.source_type == null && queryParams.type != null) {
    queryParams.source_type = queryParams.type
  }
  delete queryParams.type
  const qs = buildQuery(queryParams)
  return bgRequest<WatchlistSourcesListResponse>({
    path: `/api/v1/watchlists/sources${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistSource = async (sourceId: number): Promise<WatchlistSource> => {
  return bgRequest<WatchlistSource>({
    path: `/api/v1/watchlists/sources/${sourceId}` as any,
    method: "GET"
  })
}

// The server can spend eight seconds on each group of eight feed probes.
const feedValidationTimeoutMs = (feedCount: number): number =>
  30_000 + 10_000 * Math.ceil(feedCount / 8)

export const createWatchlistSource = async (
  source: WatchlistSourceCreate
): Promise<WatchlistSource & WatchlistSourceWriteResult> => {
  return bgRequest<WatchlistSource & WatchlistSourceWriteResult>({
    path: "/api/v1/watchlists/sources",
    method: "POST",
    ...(source.source_type === "rss" ? { timeoutMs: feedValidationTimeoutMs(1) } : {}),
    body: source
  })
}

export const updateWatchlistSource = async (
  sourceId: number,
  updates: WatchlistSourceUpdate
): Promise<WatchlistSource> => {
  return bgRequest<WatchlistSource>({
    path: `/api/v1/watchlists/sources/${sourceId}` as any,
    method: "PATCH",
    ...(updates.url || updates.source_type === "rss" ? { timeoutMs: feedValidationTimeoutMs(1) } : {}),
    body: updates
  })
}

export const deleteWatchlistSource = async (
  sourceId: number
): Promise<SourceDeleteResponse> => {
  return bgRequest<SourceDeleteResponse>({
    path: `/api/v1/watchlists/sources/${sourceId}` as any,
    method: "DELETE"
  })
}

export const detachWatchlistSource = async (watchlistId: number, sourceId: number): Promise<void> => {
  return bgRequest<void>({
    path: `/api/v1/watchlists/${watchlistId}/sources/${sourceId}`,
    method: "DELETE"
  })
}

export const restoreWatchlistSource = async (
  sourceId: number
): Promise<WatchlistSource> => {
  return bgRequest<WatchlistSource>({
    path: `/api/v1/watchlists/sources/${sourceId}/restore` as any,
    method: "POST"
  })
}

export const bulkCreateSources = async (
  sources: WatchlistSourceCreate[]
): Promise<SourcesBulkCreateResponse> => {
  return bgRequest<SourcesBulkCreateResponse>({
    path: "/api/v1/watchlists/sources/bulk",
    method: "POST",
    timeoutMs: feedValidationTimeoutMs(sources.filter((source) => source.source_type === "rss").length),
    body: { sources }
  })
}

export const importOpml = async (
  file: File,
  options?: { active?: boolean; tags?: string[]; group_id?: number; watchlist_id?: number; feedCount?: number }
): Promise<SourcesImportResponse> => {
  const data = await file.arrayBuffer()
  const fields: Record<string, unknown> = {}
  if (options?.active != null) fields.active = String(options.active)
  if (options?.group_id != null) fields.group_id = String(options.group_id)
  if (options?.watchlist_id != null) fields.watchlist_id = String(options.watchlist_id)
  if (options?.tags?.length) fields.tags = options.tags
  return bgUpload<SourcesImportResponse>({
    path: "/api/v1/watchlists/sources/import",
    method: "POST",
    timeoutMs: feedValidationTimeoutMs(options?.feedCount ?? 1),
    file: { name: file.name, type: file.type || "text/xml", data },
    fields: Object.keys(fields).length ? fields : undefined
  })
}

export const exportOpml = async (params?: {
  tag?: string[]
  group?: number[]
  type?: string
  watchlist_id?: number
}): Promise<string> => {
  const qs = buildQuery(params || {})
  return bgRequest<string>({
    path: `/api/v1/watchlists/sources/export${qs}` as any,
    method: "GET"
  })
}

export const getSourceSeenStats = async (
  sourceId: number,
  params?: { target_user_id?: number; keys_limit?: number },
  signal?: AbortSignal
): Promise<SourceSeenStats> => {
  const qs = buildQuery(params || {})
  return bgRequest<SourceSeenStats>({
    path: `/api/v1/watchlists/sources/${sourceId}/seen${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const clearSourceSeen = async (
  sourceId: number,
  params?: { target_user_id?: number; clear_backoff?: boolean }
): Promise<SourceSeenResetResponse> => {
  const qs = buildQuery(params || {})
  return bgRequest<SourceSeenResetResponse>({
    path: `/api/v1/watchlists/sources/${sourceId}/seen${qs}` as any,
    method: "DELETE"
  })
}

export const checkWatchlistSourcesNow = async (
  sourceIds: number[],
  options?: { watchlist_id?: number; all_watchlist_sources?: boolean }
): Promise<SourcesCheckNowResponse> => {
  const body:
    | { watchlist_id: number; all_watchlist_sources: true }
    | { source_ids: number[]; watchlist_id?: number } =
    options?.all_watchlist_sources && options?.watchlist_id != null
      ? { watchlist_id: options.watchlist_id, all_watchlist_sources: true }
      : options?.watchlist_id != null
        ? { source_ids: sourceIds, watchlist_id: options.watchlist_id }
        : { source_ids: sourceIds }
  return bgRequest<SourcesCheckNowResponse>({
    path: "/api/v1/watchlists/sources/check-now",
    method: "POST",
    timeoutMs: 600000,
    body
  })
}

export const testWatchlistSource = async (
  sourceId: number,
  params?: { limit?: number }
): Promise<JobPreviewResult> => {
  const qs = buildQuery(params || {})
  return bgRequest<JobPreviewResult>({
    path: `/api/v1/watchlists/sources/${sourceId}/test${qs}` as any,
    method: "POST"
  })
}

export interface WatchlistSourceDraftTestRequest {
  url: string
  source_type: "rss" | "site" | "forum"
  settings?: Record<string, unknown> | null
}

export const testWatchlistSourceDraft = async (
  payload: WatchlistSourceDraftTestRequest,
  params?: { limit?: number }
): Promise<JobPreviewResult> => {
  const qs = buildQuery(params || {})
  return bgRequest<JobPreviewResult>({
    path: `/api/v1/watchlists/sources/test${qs}` as any,
    method: "POST",
    body: payload
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Groups API
// ─────────────────────────────────────────────────────────────────────────────

export const fetchWatchlistGroups = async (
  params?: { q?: string; watchlist_id?: number; page?: number; size?: number },
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistGroup>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistGroup>>({
    path: `/api/v1/watchlists/groups${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const createWatchlistGroup = async (
  group: WatchlistGroupCreate
): Promise<WatchlistGroup> => {
  return bgRequest<WatchlistGroup>({
    path: "/api/v1/watchlists/groups",
    method: "POST",
    body: group
  })
}

export const updateWatchlistGroup = async (
  groupId: number,
  updates: Partial<WatchlistGroupCreate>
): Promise<WatchlistGroup> => {
  return bgRequest<WatchlistGroup>({
    path: `/api/v1/watchlists/groups/${groupId}` as any,
    method: "PATCH",
    body: updates
  })
}

export const deleteWatchlistGroup = async (groupId: number): Promise<void> => {
  return bgRequest<void>({
    path: `/api/v1/watchlists/groups/${groupId}` as any,
    method: "DELETE"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Tags API
// ─────────────────────────────────────────────────────────────────────────────

export const fetchWatchlistTags = async (
  params?: { q?: string; page?: number; size?: number },
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistTag>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistTag>>({
    path: `/api/v1/watchlists/tags${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Jobs API
// ─────────────────────────────────────────────────────────────────────────────

export interface FetchJobsParams {
  q?: string
  watchlist_id?: number
  active?: boolean
  page?: number
  size?: number
}

export interface JobDeleteResponse extends ReversibleDeleteResponse {
  job_id: number
}

export const fetchWatchlistJobs = async (
  params?: FetchJobsParams,
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistJob>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistJob>>({
    path: `/api/v1/watchlists/jobs${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistJob = async (jobId: number, signal?: AbortSignal): Promise<WatchlistJob> => {
  return bgRequest<WatchlistJob>({
    path: `/api/v1/watchlists/jobs/${jobId}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const createWatchlistJob = async (job: WatchlistJobCreate): Promise<WatchlistJob> => {
  return bgRequest<WatchlistJob>({
    path: "/api/v1/watchlists/jobs",
    method: "POST",
    body: job
  })
}

export const updateWatchlistJob = async (
  jobId: number,
  updates: WatchlistJobUpdate
): Promise<WatchlistJob> => {
  return bgRequest<WatchlistJob>({
    path: `/api/v1/watchlists/jobs/${jobId}` as any,
    method: "PATCH",
    body: updates
  })
}

export const deleteWatchlistJob = async (jobId: number): Promise<JobDeleteResponse> => {
  return bgRequest<JobDeleteResponse>({
    path: `/api/v1/watchlists/jobs/${jobId}` as any,
    method: "DELETE"
  })
}

export const restoreWatchlistJob = async (jobId: number): Promise<WatchlistJob> => {
  return bgRequest<WatchlistJob>({
    path: `/api/v1/watchlists/jobs/${jobId}/restore` as any,
    method: "POST"
  })
}

export const previewWatchlistSchedule = async (
  payload: WatchlistSchedulePreviewRequest,
  signal?: AbortSignal
): Promise<WatchlistSchedulePreviewResponse> => {
  return bgRequest<WatchlistSchedulePreviewResponse>({
    path: "/api/v1/watchlists/schedules/preview",
    method: "POST",
    body: payload,
    abortSignal: signal
  })
}

export const previewWatchlistJob = async (
  jobId: number,
  params?: { limit?: number; per_source?: number },
  signal?: AbortSignal
): Promise<JobPreviewResult> => {
  const qs = buildQuery(params || {})
  return bgRequest<JobPreviewResult>({
    path: `/api/v1/watchlists/jobs/${jobId}/preview${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "POST"
  })
}

export interface WatchlistAudioSettingsTestRequest {
  text: string
  voice: string
  speed: number
  model?: string
  response_format?: "mp3" | "wav" | "ogg" | "opus" | "flac" | "aac" | "webm"
}

export const testWatchlistAudioSettings = async (
  payload: WatchlistAudioSettingsTestRequest
): Promise<ArrayBuffer> => {
  const legacy = !payload.model || !payload.voice ? await getTldwTTSSelection("legacy") : undefined
  const model = payload.model || legacy?.model
  const voice = payload.voice || legacy?.voice

  return bgRequest<ArrayBuffer>({
    path: "/api/v1/audio/speech",
    method: "POST",
    headers: {
      Accept: "audio/mpeg"
    },
    body: {
      input: payload.text,
      text: payload.text,
      model,
      voice,
      speed: payload.speed,
      ...(payload.response_format ? { response_format: payload.response_format } : {})
    },
    responseType: "arrayBuffer"
  })
}

export const updateJobFilters = async (
  jobId: number,
  filtersOrPayload: WatchlistFilter[] | WatchlistFiltersPayload,
  options?: { require_include?: boolean | null }
): Promise<WatchlistFiltersPayload> => {
  const body: WatchlistFiltersPayload = Array.isArray(filtersOrPayload)
    ? {
        filters: filtersOrPayload,
        ...(options && "require_include" in options
          ? { require_include: options.require_include }
          : {})
      }
    : filtersOrPayload
  return bgRequest<WatchlistFiltersPayload>({
    path: `/api/v1/watchlists/jobs/${jobId}/filters` as any,
    method: "PATCH",
    body
  })
}

export const addJobFilters = async (
  jobId: number,
  filtersOrPayload: WatchlistFilter[] | WatchlistFiltersPayload,
  options?: { require_include?: boolean | null }
): Promise<WatchlistFiltersPayload> => {
  const body: WatchlistFiltersPayload = Array.isArray(filtersOrPayload)
    ? {
        filters: filtersOrPayload,
        ...(options && "require_include" in options
          ? { require_include: options.require_include }
          : {})
      }
    : filtersOrPayload
  return bgRequest<WatchlistFiltersPayload>({
    path: `/api/v1/watchlists/jobs/${jobId}/filters:add` as any,
    method: "POST",
    body
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Runs API
// ─────────────────────────────────────────────────────────────────────────────

export interface FetchRunsParams {
  /** Admin-only: inspect another user's data (backend-gated). */
  target_user_id?: number
  q?: string
  status?: string
  watchlist_id?: number
  page?: number
  size?: number
}

export interface ExportRunsCsvParams extends FetchRunsParams {
  scope?: "global" | "job"
  job_id?: number
  include_tallies?: boolean
  tallies_mode?: "per_run" | "aggregate"
}

export const fetchWatchlistRuns = async (
  params?: FetchRunsParams,
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistRun>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistRun>>({
    path: `/api/v1/watchlists/runs${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const fetchJobRuns = async (
  jobId: number,
  params?: { page?: number; size?: number; status?: string },
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistRun>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistRun>>({
    path: `/api/v1/watchlists/jobs/${jobId}/runs${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistRun = async (runId: number): Promise<WatchlistRun> => {
  return bgRequest<WatchlistRun>({
    path: `/api/v1/watchlists/runs/${runId}` as any,
    method: "GET"
  })
}

export const getRunDetails = async (runId: number, signal?: AbortSignal): Promise<RunDetailResponse> => {
  return bgRequest<RunDetailResponse>({
    path: `/api/v1/watchlists/runs/${runId}/details?include_tallies=true` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistRunAudio = async (
  runId: number,
  signal?: AbortSignal
): Promise<WatchlistRunAudioStatus> => {
  return bgRequest<WatchlistRunAudioStatus>({
    path: `/api/v1/watchlists/runs/${runId}/audio` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getLatestWatchlistBriefing = async (
  params: { watchlist_id?: number } = {},
  signal?: AbortSignal
): Promise<WatchlistBriefingProjection | null> => {
  try {
    return await bgRequest<WatchlistBriefingProjection>({
      path: `/api/v1/watchlists/briefings/latest${buildQuery(params)}`,
      ...(signal && { abortSignal: signal }),
      method: "GET"
    })
  } catch (error) {
    if ((error as { status?: number } | null)?.status === 404) return null
    throw error
  }
}

export const getWatchlistRunBriefing = async (
  runId: number,
  signal?: AbortSignal
): Promise<WatchlistBriefingProjection> => {
  return bgRequest<WatchlistBriefingProjection>({
    path: `/api/v1/watchlists/runs/${runId}/briefing`,
    method: "GET",
    abortSignal: signal
  })
}

// Only concurrent requests for the same account and operation share a result.
// A settled request must never consume a later intentional retry.
const pendingActions = new Map<string, Promise<unknown>>()

function submitOnce<T>(action: string, submit: () => Promise<T>): Promise<T> {
  const key = getWatchlistsAccountGeneration() + ":" + action
  const existing = pendingActions.get(key)
  if (existing) return existing as Promise<T>
  const pending = Promise.resolve(submit()).finally(() => pendingActions.delete(key))
  pendingActions.set(key, pending)
  return pending
}

export const retryWatchlistBriefingStage = async (
  runId: number,
  stage: WatchlistBriefingRetryStage,
  options: {
    regenerate?: boolean
    confirm_unknown_delivery_retry?: boolean
    signal?: AbortSignal
  } = {}
): Promise<WatchlistBriefingProjection> => {
  const { signal, ...bodyOptions } = options
  return submitOnce(`briefing:${runId}:${stage}:${!!options.regenerate}:${!!options.confirm_unknown_delivery_retry}`, () => bgRequest<WatchlistBriefingProjection>({
    path: `/api/v1/watchlists/runs/${runId}/briefing/retry`,
    method: "POST",
    body: { stage, ...bodyOptions },
    abortSignal: signal
  }))
}

export const retryWatchlistRunAudio = async (
  runId: number
): Promise<WatchlistRunStageRetryResponse> => {
  return submitOnce(`audio:${runId}`, () => bgRequest<WatchlistRunStageRetryResponse>({
    path: `/api/v1/watchlists/runs/${runId}/retry-audio` as any,
    method: "POST"
  }))
}

export const retryWatchlistRunDelivery = async (
  runId: number
): Promise<WatchlistRunStageRetryResponse> => {
  return submitOnce(`delivery:${runId}`, () => bgRequest<WatchlistRunStageRetryResponse>({
    path: `/api/v1/watchlists/runs/${runId}/retry-delivery` as any,
    method: "POST"
  }))
}

export const getWatchlistRunDiagnostics = async (
  runId: number
): Promise<WatchlistRunDiagnostics> => {
  return bgRequest<WatchlistRunDiagnostics>({
    path: `/api/v1/watchlists/runs/${runId}/diagnostics` as any,
    method: "GET"
  })
}

export const triggerWatchlistRun = async (jobId: number): Promise<WatchlistRun> => {
  return submitOnce(`run:${jobId}`, () => bgRequest<WatchlistRun>({
    path: `/api/v1/watchlists/jobs/${jobId}/run` as any,
    method: "POST",
    timeoutMs: 600000
  }))
}

export interface CancelWatchlistRunResponse {
  run_id: number
  status: string
  cancelled: boolean
  message?: string | null
}

export const cancelWatchlistRun = async (
  runId: number
): Promise<CancelWatchlistRunResponse> => {
  return bgRequest<CancelWatchlistRunResponse>({
    path: `/api/v1/watchlists/runs/${runId}/cancel` as any,
    method: "POST"
  })
}

export const exportRunsCsv = async (params?: ExportRunsCsvParams): Promise<string> => {
  const qs = buildQuery(params || {})
  return bgRequest<string>({
    path: `/api/v1/watchlists/runs/export.csv${qs}` as any,
    method: "GET"
  })
}

export const exportRunTalliesCsv = async (runId: number): Promise<string> => {
  return bgRequest<string>({
    path: `/api/v1/watchlists/runs/${runId}/tallies.csv` as any,
    method: "GET"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Scraped Items API
// ─────────────────────────────────────────────────────────────────────────────

export interface FetchItemsParams extends ScrapedItemAlertFilterParams {
  /** Admin-only: inspect another user's data (backend-gated). */
  target_user_id?: number
  run_id?: number
  job_id?: number
  source_id?: number
  group_id?: number
  watchlist_id?: number
  status?: string
  reviewed?: boolean
  queued_for_briefing?: boolean
  sort?: ScrapedItemSortMode
  include_alert_summary?: boolean
  include_noise?: boolean
  q?: string
  since?: string
  until?: string
  page?: number
  size?: number
}

export const fetchScrapedItems = async (
  params?: FetchItemsParams,
  signal?: AbortSignal
): Promise<PaginatedResponse<ScrapedItem>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<ScrapedItem>>({
    path: `/api/v1/watchlists/items${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

/** Ids of updates that report the same story, for up to 200 updates. */
export const fetchItemStories = async (itemIds: number[], signal?: AbortSignal): Promise<number[][]> => {
  const response = await bgRequest<{ stories: number[][] }>({
    path: `/api/v1/watchlists/items/stories${buildQuery({ item_ids: itemIds })}`,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
  return response.stories
}

export interface FetchItemSmartCountsParams extends ScrapedItemAlertFilterParams {
  /** Admin-only: inspect another user's data (backend-gated). */
  target_user_id?: number
  run_id?: number
  job_id?: number
  source_id?: number
  group_id?: number
  watchlist_id?: number
  status?: string
  q?: string
  since?: string
  until?: string
  queue_run_id?: number
  today_since?: string
  include_noise?: boolean
}

export const fetchScrapedItemSmartCounts = async (
  params?: FetchItemSmartCountsParams,
  signal?: AbortSignal
): Promise<ScrapedItemSmartCounts> => {
  const qs = buildQuery(params || {})
  return bgRequest<ScrapedItemSmartCounts>({
    path: `/api/v1/watchlists/items/smart-counts${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const fetchScrapedItem = async (
  itemId: number,
  signal?: AbortSignal
): Promise<ScrapedItem> => {
  return bgRequest<ScrapedItem>({
    path: `/api/v1/watchlists/items/${itemId}` as ClientPathRuntimeWithQuery,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const updateScrapedItem = async (
  itemId: number,
  updates: ScrapedItemUpdate
): Promise<ScrapedItem> => {
  return bgRequest<ScrapedItem>({
    path: `/api/v1/watchlists/items/${itemId}` as any,
    method: "PATCH",
    body: updates
  })
}

export const batchUpdateScrapedItems = async (
  payload: ScrapedItemBatchUpdateRequest
): Promise<ScrapedItemBatchUpdateResponse> => {
  return bgRequest<ScrapedItemBatchUpdateResponse>({
    path: "/api/v1/watchlists/items/batch-update" as any,
    method: "POST",
    body: payload
  })
}

export const deleteScrapedItem = async (
  itemId: number
): Promise<ScrapedItemDeleteResponse> => {
  return bgRequest<ScrapedItemDeleteResponse>({
    path: `/api/v1/watchlists/items/${itemId}` as ClientPathRuntimeWithQuery,
    method: "DELETE"
  })
}

export const batchDeleteScrapedItems = async (
  payload: ScrapedItemBatchDeleteRequest
): Promise<ScrapedItemBatchDeleteResponse> => {
  return bgRequest<ScrapedItemBatchDeleteResponse>({
    path: "/api/v1/watchlists/items/batch-delete",
    method: "POST",
    body: payload
  })
}

const MAX_SCRAPED_ITEM_RESTORE_BATCH = 5000

export const restoreScrapedItems = async (
  itemIds: number[]
): Promise<ScrapedItemRestoreResponse> => {
  if (itemIds.length <= MAX_SCRAPED_ITEM_RESTORE_BATCH) {
    return bgRequest<ScrapedItemRestoreResponse>({
      path: "/api/v1/watchlists/items/restore",
      method: "POST",
      body: { item_ids: itemIds }
    })
  }
  const restoredIds: number[] = []
  const expiredIds: number[] = []
  let restoredCount = 0
  let lastExpiredError: unknown = null

  for (let start = 0; start < itemIds.length; start += MAX_SCRAPED_ITEM_RESTORE_BATCH) {
    const chunk = itemIds.slice(start, start + MAX_SCRAPED_ITEM_RESTORE_BATCH)
    try {
      const response = await bgRequest<ScrapedItemRestoreResponse>({
        path: "/api/v1/watchlists/items/restore",
        method: "POST",
        body: { item_ids: chunk }
      })
      restoredCount += Number(response.restored_count || 0)
      if (Array.isArray(response.restored_ids)) {
        restoredIds.push(...response.restored_ids)
      }
      if (Array.isArray(response.expired_ids)) {
        expiredIds.push(...response.expired_ids)
      }
    } catch (error) {
      const status =
        typeof error === "object" && error !== null && "status" in error
          ? Number((error as { status?: unknown }).status)
          : undefined
      if (status === 410) {
        lastExpiredError = error
        expiredIds.push(...chunk)
        continue
      }
      throw error
    }
  }

  if (restoredCount === 0 && lastExpiredError !== null) {
    throw lastExpiredError
  }

  return {
    restored_count: restoredCount,
    restored_ids: restoredIds,
    expired_ids: expiredIds
  }
}

export const fetchWatchlistItemViews = async (
  watchlistId: number,
  signal?: AbortSignal
): Promise<{ items: WatchlistItemSavedView[] }> => {
  return bgRequest<{ items: WatchlistItemSavedView[] }>({
    path: `/api/v1/watchlists/${watchlistId}/item-views` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const createWatchlistItemView = async (
  watchlistId: number,
  payload: WatchlistItemSavedViewCreate
): Promise<WatchlistItemSavedView> => {
  return bgRequest<WatchlistItemSavedView>({
    path: `/api/v1/watchlists/${watchlistId}/item-views` as any,
    method: "POST",
    body: payload
  })
}

export const updateWatchlistItemView = async (
  watchlistId: number,
  viewId: number,
  payload: WatchlistItemSavedViewUpdate
): Promise<WatchlistItemSavedView> => {
  return bgRequest<WatchlistItemSavedView>({
    path: `/api/v1/watchlists/${watchlistId}/item-views/${viewId}` as any,
    method: "PATCH",
    body: payload
  })
}

export const deleteWatchlistItemView = async (
  watchlistId: number,
  viewId: number
): Promise<void> => {
  return bgRequest<void>({
    path: `/api/v1/watchlists/${watchlistId}/item-views/${viewId}` as any,
    method: "DELETE"
  })
}

export const fetchWatchlistOutputPresets = async (signal?: AbortSignal): Promise<{ items: WatchlistOutputPreset[] }> => {
  return bgRequest<{ items: WatchlistOutputPreset[] }>({
    path: "/api/v1/watchlists/job-output-presets" as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const createWatchlistOutputPreset = async (
  payload: WatchlistOutputPresetCreate
): Promise<WatchlistOutputPreset> => {
  return bgRequest<WatchlistOutputPreset>({
    path: "/api/v1/watchlists/job-output-presets" as any,
    method: "POST",
    body: payload
  })
}

export const getWatchlistOutputPreset = async (
  presetId: number
): Promise<WatchlistOutputPreset> => {
  return bgRequest<WatchlistOutputPreset>({
    path: `/api/v1/watchlists/job-output-presets/${presetId}` as any,
    method: "GET"
  })
}

export const updateWatchlistOutputPreset = async (
  presetId: number,
  payload: WatchlistOutputPresetUpdate
): Promise<WatchlistOutputPreset> => {
  return bgRequest<WatchlistOutputPreset>({
    path: `/api/v1/watchlists/job-output-presets/${presetId}` as any,
    method: "PATCH",
    body: payload
  })
}

export const applyWatchlistOutputPreset = async (
  presetId: number,
  payload: WatchlistOutputPresetApplyRequest
): Promise<WatchlistOutputPresetApplyResponse> => {
  return bgRequest<WatchlistOutputPresetApplyResponse>({
    path: `/api/v1/watchlists/job-output-presets/${presetId}/apply` as any,
    method: "POST",
    body: payload
  })
}

export const deleteWatchlistOutputPreset = async (presetId: number): Promise<void> => {
  return bgRequest<void>({
    path: `/api/v1/watchlists/job-output-presets/${presetId}` as any,
    method: "DELETE"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Outputs API
// ─────────────────────────────────────────────────────────────────────────────

export interface FetchOutputsParams {
  job_id?: number
  run_id?: number
  watchlist_id?: number
  delivery_status?: string
  page?: number
  size?: number
}

export const fetchWatchlistOutputs = async (
  params?: FetchOutputsParams,
  signal?: AbortSignal
): Promise<PaginatedResponse<WatchlistOutput>> => {
  const qs = buildQuery(params || {})
  return bgRequest<PaginatedResponse<WatchlistOutput>>({
    path: `/api/v1/watchlists/outputs${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistOutput = async (outputId: number): Promise<WatchlistOutput> => {
  return bgRequest<WatchlistOutput>({
    path: `/api/v1/watchlists/outputs/${outputId}` as any,
    method: "GET"
  })
}

export const createWatchlistOutput = async (
  output: WatchlistOutputCreate
): Promise<WatchlistOutput> => {
  return bgRequest<WatchlistOutput>({
    path: "/api/v1/watchlists/outputs",
    method: "POST",
    body: output
  })
}

export const deleteWatchlistOutput = async (
  outputId: number
): Promise<WatchlistOutputDeleteResponse> => {
  return bgRequest<WatchlistOutputDeleteResponse>({
    path: `/api/v1/watchlists/outputs/${outputId}` as ClientPathRuntimeWithQuery,
    method: "DELETE"
  })
}

export const restoreWatchlistOutput = async (
  outputId: number
): Promise<WatchlistOutput> => {
  return bgRequest<WatchlistOutput>({
    path: `/api/v1/watchlists/outputs/${outputId}/restore` as ClientPathRuntimeWithQuery,
    method: "POST"
  })
}

export const getWatchlistOutputDownloadPath = (outputId: number): ClientPathRuntimeWithQuery =>
  `/api/v1/watchlists/outputs/${outputId}/download` as ClientPathRuntimeWithQuery

export const downloadWatchlistOutput = async (outputId: number, signal?: AbortSignal): Promise<string> => {
  return bgRequest<string>({
    path: `/api/v1/watchlists/outputs/${outputId}/download` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const downloadWatchlistOutputBinary = async (outputId: number): Promise<ArrayBuffer> => {
  return bgRequest<ArrayBuffer>({
    path: `/api/v1/watchlists/outputs/${outputId}/download` as any,
    method: "GET",
    responseType: "arrayBuffer"
  })
}

export const getWatchlistOutputEvidence = async (
  outputId: number,
  signal?: AbortSignal
): Promise<WatchlistOutputEvidenceResponse> => {
  return bgRequest<WatchlistOutputEvidenceResponse>({
    path: `/api/v1/watchlists/outputs/${outputId}/evidence` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistOutputReadiness = async (
  outputId: number
): Promise<WatchlistReportReadiness> => {
  return bgRequest<WatchlistReportReadiness>({
    path: `/api/v1/watchlists/outputs/${outputId}/readiness` as any,
    method: "GET"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Templates API
// ─────────────────────────────────────────────────────────────────────────────

export interface JobOutputTemplateSummary {
  id: string
  name: string
  format: "md" | "html" | "mp3" | string
  updated_at?: string | null
}

export const fetchJobOutputTemplates = async (
  params?: { q?: string; limit?: number; offset?: number },
  signal?: AbortSignal
): Promise<{ items: JobOutputTemplateSummary[]; total: number }> => {
  const qs = buildQuery(params || {})
  const data = await bgRequest<{ items?: Array<Record<string, unknown>>; total?: number }>({
    path: `/api/v1/outputs/templates${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
  const items = Array.isArray(data?.items)
    ? data.items
      .filter((item) => typeof item?.name === "string" && item.name.trim().length > 0)
      .map((item) => ({
        id: String(item.id),
        name: String(item.name).trim(),
        format: typeof item.format === "string" ? item.format : "md",
        updated_at: typeof item.updated_at === "string" ? item.updated_at : null
      }))
    : []
  return {
    items,
    total: Number.isFinite(data?.total) ? Number(data.total) : items.length
  }
}

export const fetchWatchlistTemplates = async (signal?: AbortSignal): Promise<{ items: WatchlistTemplate[] }> => {
  return bgRequest<{ items: WatchlistTemplate[] }>({
    path: "/api/v1/watchlists/templates",
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistTemplate = async (
  templateName: string,
  options?: { version?: number },
  signal?: AbortSignal
): Promise<WatchlistTemplate> => {
  const qs = buildQuery(options || {})
  return bgRequest<WatchlistTemplate>({
    path: `/api/v1/watchlists/templates/${encodeURIComponent(templateName)}${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const getWatchlistTemplateVersions = async (
  templateName: string,
  signal?: AbortSignal
): Promise<{ items: WatchlistTemplateVersionSummary[] }> => {
  return bgRequest<{ items: WatchlistTemplateVersionSummary[] }>({
    path: `/api/v1/watchlists/templates/${encodeURIComponent(templateName)}/versions` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const createWatchlistTemplate = async (
  template: WatchlistTemplateCreate
): Promise<WatchlistTemplate> => {
  return bgRequest<WatchlistTemplate>({
    path: "/api/v1/watchlists/templates",
    method: "POST",
    body: template
  })
}

export const deleteWatchlistTemplate = async (templateName: string): Promise<void> => {
  return bgRequest<void>({
    path: `/api/v1/watchlists/templates/${encodeURIComponent(templateName)}` as any,
    method: "DELETE"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Settings API
// ─────────────────────────────────────────────────────────────────────────────

export const getWatchlistSettings = async (signal?: AbortSignal): Promise<WatchlistSettings> => {
  return bgRequest<WatchlistSettings>({
    path: "/api/v1/watchlists/settings",
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

export const recordWatchlistsOnboardingTelemetry = async (
  payload: WatchlistsOnboardingTelemetryPayload
): Promise<WatchlistsOnboardingTelemetryResponse> => {
  return bgRequest<WatchlistsOnboardingTelemetryResponse>({
    path: "/api/v1/watchlists/telemetry/onboarding" as any,
    method: "POST",
    body: payload
  })
}

export const recordWatchlistsIaExperimentTelemetry = async (
  payload: WatchlistsIaExperimentTelemetryPayload
): Promise<WatchlistsIaExperimentTelemetryResponse> => {
  return bgRequest<WatchlistsIaExperimentTelemetryResponse>({
    path: "/api/v1/watchlists/telemetry/ia-experiment" as any,
    method: "POST",
    body: payload
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Claim Clusters API
// ─────────────────────────────────────────────────────────────────────────────

export const fetchJobClaimClusters = async (
  jobId: number,
  signal?: AbortSignal
): Promise<WatchlistClusterSubscription[]> => {
  const response = await bgRequest<{ clusters: WatchlistClusterSubscription[] }>({
    path: `/api/v1/watchlists/jobs/${jobId}/clusters` as ClientPathRuntimeWithQuery,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
  return response.clusters
}

export const subscribeJobToCluster = async (
  jobId: number,
  clusterId: number
): Promise<void> => {
  return bgRequest<void>({
    path: `/api/v1/watchlists/jobs/${jobId}/clusters` as ClientPathRuntimeWithQuery,
    method: "POST",
    body: { cluster_id: clusterId }
  })
}

export const unsubscribeJobFromCluster = async (
  jobId: number,
  clusterId: number
): Promise<void> => {
  return bgRequest<void>({
    path: `/api/v1/watchlists/jobs/${jobId}/clusters/${clusterId}` as ClientPathRuntimeWithQuery,
    method: "DELETE"
  })
}

export const fetchClaimClusters = async (params?: {
  limit?: number
  offset?: number
  keyword?: string
  since?: string
  min_size?: number
  watchlisted?: boolean
}, signal?: AbortSignal): Promise<ClaimCluster[]> => {
  const qs = buildQuery(params || {})
  return bgRequest<ClaimCluster[]>({
    path: `/api/v1/claims/clusters${qs}` as any,
    ...(signal && { abortSignal: signal }),
    method: "GET"
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// Template Validation & Preview
// ─────────────────────────────────────────────────────────────────────────────

export interface TemplateValidationError {
  line?: number | null
  column?: number | null
  message: string
}

export interface TemplateValidationResult {
  valid: boolean
  errors: TemplateValidationError[]
}

export interface TemplatePreviewResult {
  rendered: string
  context_keys: string[]
  warnings: string[]
}

export interface TemplateComposerSectionRequest {
  run_id: number
  block_id: string
  prompt: string
  input_scope?: "all_items" | "top_items" | "selected_items"
  style?: string
  length_target?: "short" | "medium" | "long"
}

export interface TemplateComposerSectionResult {
  block_id: string
  content: string
  warnings: string[]
  diagnostics: Record<string, unknown>
}

export interface TemplateComposerFlowSection {
  id: string
  content: string
}

export type TemplateComposerFlowCheckMode = "suggest_only" | "auto_apply"

export interface TemplateComposerFlowIssue {
  section_id?: string | null
  severity: "info" | "warning"
  message: string
}

export interface TemplateComposerFlowCheckResult {
  mode: TemplateComposerFlowCheckMode
  issues: TemplateComposerFlowIssue[]
  diff: string
  sections: TemplateComposerFlowSection[]
}

export const validateWatchlistTemplate = async (
  content: string,
  format: "md" | "html" = "md"
): Promise<TemplateValidationResult> => {
  return bgRequest<TemplateValidationResult>({
    path: "/api/v1/watchlists/templates/validate" as any,
    method: "POST",
    body: { content, format }
  })
}

export const previewWatchlistTemplate = async (
  content: string,
  runId: number,
  format: "md" | "html" = "md",
  signal?: AbortSignal
): Promise<TemplatePreviewResult> => {
  return bgRequest<TemplatePreviewResult>({
    path: "/api/v1/watchlists/templates/preview" as any,
    method: "POST",
    body: { content, format, run_id: runId },
    abortSignal: signal
  })
}

export const composeWatchlistTemplateSection = async (
  payload: TemplateComposerSectionRequest
): Promise<TemplateComposerSectionResult> => {
  return bgRequest<TemplateComposerSectionResult>({
    path: "/api/v1/watchlists/templates/compose/section" as any,
    method: "POST",
    body: payload
  })
}

export const flowCheckWatchlistTemplateSections = async (payload: {
  run_id: number
  mode: TemplateComposerFlowCheckMode
  sections: TemplateComposerFlowSection[]
}): Promise<TemplateComposerFlowCheckResult> => {
  return bgRequest<TemplateComposerFlowCheckResult>({
    path: "/api/v1/watchlists/templates/compose/flow-check" as any,
    method: "POST",
    body: payload
  })
}

// ─────────────────────────────────────────────────────────────────────────────
// WebSub & Reading List Integration API
// ─────────────────────────────────────────────────────────────────────────────

export const getFeedWebSubStatus = async (
  feedId: number,
  signal?: AbortSignal
): Promise<WebSubStatus | null> => {
  try {
    return await bgRequest<WebSubStatus>({
      path: `/api/v1/collections/feeds/${feedId}/websub` as ClientPathRuntimeWithQuery,
      ...(signal && { abortSignal: signal }),
      method: "GET"
    })
  } catch (error) {
    if ((error as { status?: number } | null)?.status === 404) return null
    throw error
  }
}

export const subscribeFeedWebSub = async (
  feedId: number,
  options?: { lease_seconds?: number }
): Promise<WebSubStatus> => {
  return bgRequest<WebSubStatus>({
    path: `/api/v1/collections/feeds/${feedId}/websub/subscribe` as ClientPathRuntimeWithQuery,
    method: "POST",
    body: options?.lease_seconds != null ? { lease_seconds: options.lease_seconds } : {}
  })
}

export const unsubscribeFeedWebSub = async (
  feedId: number
): Promise<WebSubUnsubscribeResponse> => {
  return bgRequest<WebSubUnsubscribeResponse>({
    path: `/api/v1/collections/feeds/${feedId}/websub` as ClientPathRuntimeWithQuery,
    method: "DELETE"
  })
}

export interface SaveWatchlistItemToReadingListPayload {
  url: string
  title?: string | null
  tags?: string[]
  notes?: string
  summary?: string | null
  content?: string | null
  favorite?: boolean
  status?: string
}

export interface ReadingListSavedItem {
  id: number | string
  url?: string | null
  title?: string | null
  status?: string | null
  favorite?: boolean
  tags?: string[]
  [key: string]: unknown
}

export const saveWatchlistItemToReadingList = async (
  item:
    | Pick<ScrapedItem, "url" | "title" | "summary" | "content" | "tags">
    | SaveWatchlistItemToReadingListPayload,
  options?: { notes?: string; favorite?: boolean; status?: string }
): Promise<ReadingListSavedItem> => {
  const url = String(item.url || "").trim()
  if (!url) {
    throw new Error("Cannot save item without a URL to Reading List")
  }
  const body: Record<string, unknown> = {
    url,
    ...(item.title ? { title: item.title } : {}),
    ...(Array.isArray(item.tags) && item.tags.length > 0 ? { tags: item.tags } : {}),
    ...(item.summary ? { summary: item.summary } : {}),
    ...(item.content ? { content: item.content } : {}),
    ...("notes" in item && item.notes ? { notes: item.notes } : {}),
    ...(options?.notes ? { notes: options.notes } : {}),
    ...("favorite" in item && typeof item.favorite === "boolean"
      ? { favorite: item.favorite }
      : {}),
    ...(typeof options?.favorite === "boolean" ? { favorite: options.favorite } : {}),
    ...("status" in item && item.status ? { status: item.status } : {}),
    ...(options?.status ? { status: options.status } : {})
  }
  return bgRequest<ReadingListSavedItem>({
    path: "/api/v1/reading/save" as ClientPathRuntimeWithQuery,
    method: "POST",
    body
  })
}
