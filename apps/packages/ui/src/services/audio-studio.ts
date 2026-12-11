import { bgRequest, type BgRequestInit } from "@/services/background-proxy"
import { buildQuery } from "@/services/resource-client"
import { resolveBrowserRequestTransport } from "@/services/tldw/request-core"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { AllowedPath } from "@/services/tldw/openapi-guard"
import { parseHttpOrigin } from "@/utils/absolute-url-guard"
import { MAX_SECTION_SOURCE_BYTES, type SectionWavMetadata } from "@/utils/section-wav"
import type { LegacyAudiobookProjectMigrationPayload } from "@/db/dexie/audiobook-projects"

import { normalizeTtsProvidersResponse } from "@/services/tldw/audio-providers"
import { extractVoices } from "@/services/tldw/audio-voices"
import { normalizeTtsProviderKey } from "@/services/tldw/tts-provider-keys"
import { requestScopeFields, type ServicePromptRequestScope } from "@/services/tldw/domains/service-prompts"

export type AudioStudioRequestOptions = {
  requestScope?: ServicePromptRequestScope
  signal?: AbortSignal
  assertCurrent?: () => void
  assertCanWrite?: () => void
}

const request = async <T>(init: BgRequestInit, options?: AudioStudioRequestOptions): Promise<T> => {
  options?.assertCurrent?.()
  options?.signal?.throwIfAborted()
  if (!["GET", "HEAD"].includes(String(init.method ?? "GET").toUpperCase())) options?.assertCanWrite?.()
  const fields = options?.requestScope ? requestScopeFields(options.requestScope) : {}
  try {
    return await bgRequest<T>({ ...init, ...fields,
      ...((fields.headers || init.headers) ? { headers: { ...fields.headers, ...init.headers } } : {}),
      ...(options ? { abortSignal: options.signal, timeoutMs: init.timeoutMs ?? 15000 } : {})
    })
  } finally {
    options?.assertCurrent?.()
    options?.signal?.throwIfAborted()
  }
}

const SECTION_WAV_TIMEOUT_MS = 120000

// Keep one transfer deadline across header waits, response reads, and authentication retries.
const requestSectionWav = async <T>(init: BgRequestInit, options?: AudioStudioRequestOptions): Promise<T> => {
  const deadline = new AbortController()
  const timeout = setTimeout(() => {
    deadline.abort(Object.assign(new Error("Section WAV transfer timed out."), { status: 0, code: "REQUEST_TIMEOUT" }))
  }, SECTION_WAV_TIMEOUT_MS)
  const signal = options?.signal ? AbortSignal.any([options.signal, deadline.signal]) : deadline.signal
  try {
    return await request<T>({ ...init, timeoutMs: SECTION_WAV_TIMEOUT_MS }, { ...options, signal })
  } finally {
    clearTimeout(timeout)
  }
}

export type AudioStudioWorkflow = "narration" | "podcast" | "briefing" | "music"
export type AudioStudioProjectStatus = "draft" | "active" | "archived" | string
export type AudioStudioTrackKind =
  | "speech"
  | "music"
  | "sfx"
  | "ambience"
  | "mixed"
  | string
export type AudioStudioClipType =
  | "speech"
  | "music"
  | "sfx"
  | "ambience"
  | "imported"
  | "render"
  | string

export type AudioStudioWorkflowSummary = {
  id: AudioStudioWorkflow
  label: string
  description?: string
  priority?: number
}

export type AudioStudioWorkflowListResponse = {
  workflows: AudioStudioWorkflowSummary[]
}

export type AudioStudioSection = {
  section_id: string
  workflow: AudioStudioWorkflow
  title: string
  body_text?: string
  speaker_id?: string
  order: number
  order_index?: number
  revision_id?: string
  settings?: Record<string, unknown>
}

export type AudioStudioTrack = {
  track_id: string
  name: string
  kind: AudioStudioTrackKind
  order: number
  order_index?: number
  muted?: boolean
  solo?: boolean
  revision_id?: string
  settings?: Record<string, unknown>
}

export type AudioStudioClip = {
  clip_id: string
  track_id: string
  section_id?: string
  title?: string
  clip_type?: AudioStudioClipType
  artifact_id?: string
  start_ms: number
  duration_ms?: number
  volume?: number
  fade_in_ms?: number
  fade_out_ms?: number
  muted?: boolean
  revision_id?: string
  settings?: Record<string, unknown>
}

export type AudioStudioProject = {
  project_id: string
  title: string
  workflow: AudioStudioWorkflow
  status: AudioStudioProjectStatus
  description?: string
  revision_id?: string
  current_revision_id?: string
  updated_at?: string
  created_at?: string
  settings?: Record<string, unknown>
  sections?: AudioStudioSection[]
  tracks?: AudioStudioTrack[]
  clips?: AudioStudioClip[]
  section_editing_enabled?: boolean
  has_section_audio?: boolean
  ready_export_enabled?: boolean
}

export type AudioStudioProjectListResponse = {
  projects: AudioStudioProject[]
  limit: number
  offset: number
  total?: number
}

export type AudioStudioArtifact = {
  artifact_id: string
  artifact_type: string
  provider?: string | null
  mime_type?: string | null
  size_bytes?: number | null
  source_resource_kind?: string | null
  source_resource_id?: string | null
  source_revision_id?: string | null
  metadata: Record<string, unknown>
  created_at: string
}

export type AudioStudioArtifactListResponse = {
  artifacts: AudioStudioArtifact[]
  limit: number
  offset: number
}

export type SectionAudioSource =
  | { artifact_id: string; stage_id?: never }
  | { stage_id: string; artifact_id?: never }

export type SectionWavInfo = SectionWavMetadata & { sha256: string }

export type SectionEditManifest = {
  schema_version: 1
  sample_rate_hz: 48000
  master_gain: number
  tracks: {
    track_id: string
    label: string
    gain: number
    pan: number
    muted: boolean
    solo: boolean
  }[]
  clips: {
    clip_id: string
    track_id: string
    source: SectionAudioSource
    source_in_frame: number
    source_out_frame: number
    start_frame: number
    gain: number
    muted: boolean
    fade_in_frames: number
    fade_out_frames: number
  }[]
  crossfades: { first_clip_id: string; second_clip_id: string }[]
  markers: { marker_id: string; frame: number; label: string }[]
}

type SectionAudioReceiptOperation = "save_edit" | "publish_mix" | "change_ready"

export type SectionEditorRead = {
  audio_state_version: number
  edit_id: string | null
  manifest: SectionEditManifest | null
  sources: Record<string, SectionWavInfo>
  ready_artifact_id: string | null
  receipt: {
    operation: SectionAudioReceiptOperation
    request_key: string
    result: Record<string, unknown>
  } | null
}

export type SectionReadyState = Pick<SectionEditorRead, "audio_state_version" | "edit_id" | "ready_artifact_id">

export type ChangeSectionReadyRequest = {
  artifact_id: string | null
  expected_audio_state_version: number
  request_key: string
}

export type ReadyAudioProvenance = "current_mix" | "earlier_mix" | "current_take" | "older_take" | "unverified_take"

export type ReadyExportReview = {
  project_id: string
  project_revision_id: string
  review_id: string
  sections: (SectionReadyState & {
    section_id: string
    title: string
    included: boolean
    eligible: boolean
    artifact_type: "section_audio_mix" | "generated_audio" | null
    provenance: ReadyAudioProvenance | null
    source_revision_id: string | null
  })[]
  can_queue: boolean
}

export type QueueReadyExportRequest = {
  review_id: string
  omitted_section_ids: string[]
  idempotency_key: string
}

type ReserveSectionStageRequest = {
  request_key: string
  byte_length: number
  sha256: string
  derived_from?: SectionAudioSource | null
}

export type SectionAudioStage = {
  stage_id: string
  expires_at: string
  status: "reserved" | "uploaded" | "promoted"
  wav_info: SectionWavInfo | null
}

type SaveSectionEditRequest = {
  expected_audio_state_version: number
  manifest: SectionEditManifest
  request_key: string
}

export type SavedSectionEdit = {
  edit_id: string
  audio_state_version: number
  manifest: SectionEditManifest
}

type PublishSectionMixRequest = {
  edit_id: string
  stage_id: string
  request_key: string
}

export type AudioStudioMediaTicketPurpose = "playback" | "download"

export type AudioStudioMediaTicketResponse = {
  ticket_path: string
  ticket_url?: string | null
  expires_at: string
  purpose: AudioStudioMediaTicketPurpose,
  options?: AudioStudioRequestOptions
  artifact_id: string
}

export type AudioStudioResolvedMediaTicket = AudioStudioMediaTicketResponse & {
  ticket_url: string
}

export type ListAudioStudioProjectsParams = {
  workflow?: AudioStudioWorkflow
  includeArchived?: boolean
  archivedOnly?: boolean
}

export type CreateAudioStudioProjectRequest = {
  title: string
  workflow: AudioStudioWorkflow
  description?: string
  settings?: Record<string, unknown>
}

export type UpdateAudioStudioProjectRequest = Partial<
  Pick<CreateAudioStudioProjectRequest, "title" | "description" | "settings">
> & {
  base_revision_id: string
}

export type AudioStudioSectionUpsertRequest = {
  base_revision_id: string
  title?: string
  body_text?: string
  speaker_id?: string
  order_index?: number
  settings?: Record<string, unknown>
  metadata?: Record<string, unknown>
}

export type AudioStudioSectionResponse = {
  section_id: string
  workflow: AudioStudioWorkflow
  title?: string | null
  body_text?: string | null
  speaker_id?: string | null
  order_index: number
  settings?: Record<string, unknown>
  current_revision_id?: string | null
  archived_at?: string | null
}

export type AudioStudioTrackUpsertRequest = {
  base_revision_id: string
  name: string
  kind: AudioStudioTrackKind
  order_index?: number
  muted?: boolean
  solo?: boolean
  volume?: number
  settings?: Record<string, unknown>
  metadata?: Record<string, unknown>
}

export type AudioStudioTrackResponse = {
  track_id: string
  name: string
  kind: AudioStudioTrackKind
  order_index: number
  muted: boolean
  solo: boolean
  volume: number
  settings?: Record<string, unknown>
  current_revision_id?: string | null
  archived_at?: string | null
}

export type AudioStudioClipUpsertRequest = {
  base_revision_id: string
  track_id: string
  section_id?: string
  title?: string
  clip_type: AudioStudioClipType
  artifact_id?: string
  start_ms: number
  duration_ms?: number
  volume?: number
  fade_in_ms?: number
  fade_out_ms?: number
  muted?: boolean
  settings?: Record<string, unknown>
  metadata?: Record<string, unknown>
}

export type AudioStudioClipResponse = {
  clip_id: string
  section_id?: string | null
  track_id: string
  title?: string | null
  clip_type: AudioStudioClipType
  start_ms: number
  duration_ms?: number | null
  volume: number
  fade_in_ms: number
  fade_out_ms: number
  muted: boolean
  artifact_id?: string | null
  settings?: Record<string, unknown>
  current_revision_id?: string | null
  archived_at?: string | null
}

export type AudioStudioGenerationCreateRequest = {
  kind: "speech" | "music" | "script" | string
  provider: string | Record<string, unknown>
  idempotency_key: string
  target_resource_kind:
    | "section"
    | "track"
    | "clip"
    | "artifact"
    | "render"
    | "export"
    | string
  target_resource_id: string
  target_revision_id: string
  options?: Record<string, unknown>
}

type AudioStudioOutputCreateRequest = Pick<AudioStudioGenerationCreateRequest,
  "idempotency_key" | "target_resource_kind" | "target_resource_id" | "target_revision_id" | "options"> & { settings?: Record<string, unknown> }
export type AudioStudioRenderCreateRequest = AudioStudioOutputCreateRequest & { render_type: "preview_mix" | "final_mix" }
export type AudioStudioExportCreateRequest = AudioStudioOutputCreateRequest & {
  export_type: "single_audio" | "zip_package" | "narration_package" | "package"
  source_render_id?: string
}

export type AudioStudioJobResponse = {
  job_id: string
  status: string
  project_id?: string
}

export type AudiobookMigrationPreviewRequest = {
  legacy_project_id?: string
  project_payload?: LegacyAudiobookProjectMigrationPayload | Record<string, unknown>
  options?: Record<string, unknown>
}

export type AudiobookMigrationCommitRequest = {
  legacy_project_id?: string
  preview_id?: string
  project_payload?: LegacyAudiobookProjectMigrationPayload | Record<string, unknown>
  options?: Record<string, unknown>
  idempotency_key: string
}

export type AudiobookMigrationCounts = {
  projects?: number
  chapters?: number
  audio_assets?: number
  audioAssets?: number
  [key: string]: unknown
}

export type AudiobookMigrationResponse = {
  preview_id?: string
  fingerprint?: string
  workflow?: AudioStudioWorkflow
  project_count?: number
  section_count?: number
  audio_reference_count?: number
  needs_regeneration_count?: number
  warnings?: string[]
  project?: AudioStudioProject
  imported_section_count?: number
  replayed?: boolean
  counts?: AudiobookMigrationCounts
}

const JSON_HEADERS = { "Content-Type": "application/json" }
const API_BASE = "/api/v1/audio-studio"
const PROJECT_LIST_PAGE_SIZE = 100

const apiPath = (path: string) => path as AllowedPath
const projectPath = (projectId: string) =>
  apiPath(`${API_BASE}/projects/${encodeURIComponent(projectId)}`)
const resourcePath = (projectId: string, resource: string, resourceId: string) =>
  apiPath(
    `${API_BASE}/projects/${encodeURIComponent(projectId)}/${resource}/${encodeURIComponent(resourceId)}`
  )
const sectionEditorPath = (projectId: string, sectionId: string) =>
  `${resourcePath(projectId, "sections", sectionId)}/editor`

export const listAudioStudioWorkflows = async (options?: AudioStudioRequestOptions): Promise<
  AudioStudioWorkflowSummary[]
> => {
  const response = await request<AudioStudioWorkflowListResponse>({
    path: apiPath(`${API_BASE}/workflows`),
    method: "GET"
  }, options)
  return response.workflows
}

export const listAudioStudioProjects = async (
  params: ListAudioStudioProjectsParams = {},
  options?: AudioStudioRequestOptions
): Promise<AudioStudioProject[]> => {
  const archived: AudioStudioProject[] = []
  let offset = 0
  while (true) {
    const query = buildQuery({
      workflow: params.workflow,
      include_archived: params.archivedOnly ? true : params.includeArchived,
      ...(params.archivedOnly ? { limit: PROJECT_LIST_PAGE_SIZE, offset } : {})
    })
    const response = await request<AudioStudioProjectListResponse>({
      path: apiPath(`${API_BASE}/projects${query}`),
      method: "GET"
    }, options)
    if (!params.archivedOnly) return response.projects
    archived.push(...response.projects.filter((project) => project.status === "archived"))
    if (response.projects.length < PROJECT_LIST_PAGE_SIZE) return archived
    offset += response.projects.length
  }
}

export const listAudioStudioArtifacts = async (
  projectId: string,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioArtifact[]> => {
  const artifacts: AudioStudioArtifact[] = []
  let offset = 0
  while (true) {
    const response = await request<AudioStudioArtifactListResponse>({
      path: apiPath(`${projectPath(projectId)}/artifacts${buildQuery({ limit: 100, offset })}`), method: "GET"
    }, options)
    artifacts.push(...response.artifacts)
    if (response.artifacts.length < 100) return artifacts
    offset += response.artifacts.length
  }
}

export const getAudioStudioArtifactMediaPath = (
  projectId: string,
  artifactId: string,
  options: { download?: boolean } = {}
): string => {
  const path = `${projectPath(projectId)}/artifacts/${encodeURIComponent(artifactId)}/media`
  return options.download ? `${path}?download=true` : path
}

export const fetchSectionSourceWav = (
  projectId: string,
  artifactId: string,
  options?: AudioStudioRequestOptions
): Promise<ArrayBuffer> => requestSectionWav<ArrayBuffer>({
  path: apiPath(getAudioStudioArtifactMediaPath(projectId, artifactId)),
  method: "GET",
  responseType: "arrayBuffer",
  maxResponseBytes: MAX_SECTION_SOURCE_BYTES
}, options)

const isAbsoluteHttpUrl = (value: string | null | undefined): value is string =>
  typeof value === "string" && /^https?:\/\//i.test(value) && parseHttpOrigin(value) !== null

const MEDIA_TICKET_PATH = /^\/api\/v1\/audio-studio\/media-tickets\/[\w-]+$/

const resolveAudioStudioTicketBrowserUrl = async (
  ticket: AudioStudioMediaTicketResponse, options?: AudioStudioRequestOptions
): Promise<string> => {
  if (isAbsoluteHttpUrl(ticket.ticket_url)) {
    return ticket.ticket_url
  }
  const path = ticket.ticket_path
  if (typeof path !== "string" || !MEDIA_TICKET_PATH.test(path)) {
    throw new Error("Invalid Audio Studio media ticket path")
  }
  const config = options?.requestScope?.config ?? await tldwClient.getConfig().catch(() => null)
  const { kind, url } = resolveBrowserRequestTransport({ config, path })
  if (kind === "absolute" && url !== path && !isAbsoluteHttpUrl(url)) {
    throw new Error("Invalid Audio Studio media ticket URL")
  }
  return url
}

export const mintAudioStudioArtifactMediaTicket = async (
  projectId: string,
  artifactId: string,
  purpose: AudioStudioMediaTicketPurpose,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioResolvedMediaTicket> => {
  const response = await request<AudioStudioMediaTicketResponse>({
    path: apiPath(
      `${projectPath(projectId)}/artifacts/${encodeURIComponent(artifactId)}/tickets`
    ),
    method: "POST",
    headers: JSON_HEADERS,
    body: { purpose }
  }, options)
  return {
    ...response,
    ticket_url: await resolveAudioStudioTicketBrowserUrl(response, options)
  }
}

export const fetchAudioStudioArtifactBlob = async (
  projectId: string,
  artifact: Pick<AudioStudioArtifact, "artifact_id" | "mime_type">,
  options?: AudioStudioRequestOptions
): Promise<Blob> => {
  const response = await request<{
    ok: boolean
    status: number
    data?: ArrayBuffer
    error?: string
    headers?: Record<string, string>
  }>({
    path: apiPath(getAudioStudioArtifactMediaPath(projectId, artifact.artifact_id)),
    method: "GET",
    responseType: "arrayBuffer",
    returnResponse: true
  }, options)
  if (!response?.ok) {
    throw new Error(response?.error || `Audio Studio artifact fetch failed: ${response?.status ?? "unknown"}`)
  }
  const headers = new Headers(response.headers || {})
  return new Blob([response.data ?? new Uint8Array()], {
    type: headers.get("content-type") || artifact.mime_type || "application/octet-stream"
  })
}

export const createAudioStudioProject = async (
  body: CreateAudioStudioProjectRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioProject> =>
  request<AudioStudioProject>({
    path: apiPath(`${API_BASE}/projects`),
    method: "POST",
    headers: JSON_HEADERS,
    body
  }, options)

export const updateAudioStudioProject = async (
  projectId: string,
  body: UpdateAudioStudioProjectRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioProject> =>
  request<AudioStudioProject>({
    path: projectPath(projectId),
    method: "PATCH",
    headers: JSON_HEADERS,
    body
  }, options)

export const upsertAudioStudioSection = async (
  projectId: string,
  sectionId: string,
  body: AudioStudioSectionUpsertRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioSectionResponse> =>
  request<AudioStudioSectionResponse>({
    path: resourcePath(projectId, "sections", sectionId),
    method: "PUT",
    headers: JSON_HEADERS,
    body
  }, options)

export const upsertAudioStudioTrack = async (
  projectId: string,
  trackId: string,
  body: AudioStudioTrackUpsertRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioTrackResponse> =>
  request<AudioStudioTrackResponse>({
    path: resourcePath(projectId, "tracks", trackId),
    method: "PUT",
    headers: JSON_HEADERS,
    body
  }, options)

export const upsertAudioStudioClip = async (
  projectId: string,
  clipId: string,
  body: AudioStudioClipUpsertRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioClipResponse> =>
  request<AudioStudioClipResponse>({
    path: resourcePath(projectId, "clips", clipId),
    method: "PUT",
    headers: JSON_HEADERS,
    body
  }, options)

export const createAudioStudioGeneration = async (
  projectId: string,
  body: AudioStudioGenerationCreateRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioJobResponse> =>
  request<AudioStudioJobResponse>({
    path: apiPath(`${projectPath(projectId)}/generations`),
    method: "POST",
    headers: JSON_HEADERS,
    body
  }, options)

export const createAudioStudioRender = async (
  projectId: string,
  body: AudioStudioRenderCreateRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioJobResponse> =>
  request<AudioStudioJobResponse>({
    path: apiPath(`${projectPath(projectId)}/renders`),
    method: "POST",
    headers: JSON_HEADERS,
    body
  }, options)

export const createAudioStudioExport = async (
  projectId: string,
  body: AudioStudioExportCreateRequest,
  options?: AudioStudioRequestOptions
): Promise<AudioStudioJobResponse> =>
  request<AudioStudioJobResponse>({
    path: apiPath(`${projectPath(projectId)}/exports`),
    method: "POST",
    headers: JSON_HEADERS,
    body
  }, options)

export const previewAudiobookMigration = async (
  body: AudiobookMigrationPreviewRequest,
  options?: AudioStudioRequestOptions
): Promise<AudiobookMigrationResponse> =>
  request<AudiobookMigrationResponse>({
    path: apiPath(`${API_BASE}/migrations/audiobook/preview`),
    method: "POST",
    headers: JSON_HEADERS,
    body
  }, options)

export const commitAudiobookMigration = async (
  body: AudiobookMigrationCommitRequest,
  options?: AudioStudioRequestOptions
): Promise<AudiobookMigrationResponse> =>
  request<AudiobookMigrationResponse>({
    path: apiPath(`${API_BASE}/migrations/audiobook/commit`),
    method: "POST",
    headers: JSON_HEADERS,
    body
  }, options)

export const getAudioStudioProject = (projectId: string, options?: AudioStudioRequestOptions) =>
  request<AudioStudioProject>({ path: projectPath(projectId), method: "GET" }, options)

export const archiveAudioStudioProject = (
  projectId: string,
  baseRevisionId: string,
  options?: AudioStudioRequestOptions
) => request<{ project_id: string; archived: true; current_revision_id: string }>({
  path: projectPath(projectId),
  method: "DELETE",
  headers: JSON_HEADERS,
  body: { base_revision_id: baseRevisionId }
}, options)

export const readSectionEditor = (
  projectId: string,
  sectionId: string,
  options?: AudioStudioRequestOptions,
  receipt?: { operation: SectionAudioReceiptOperation; requestKey: string }
) => request<SectionEditorRead>({
  path: apiPath(`${sectionEditorPath(projectId, sectionId)}${buildQuery({
    receipt_operation: receipt?.operation,
    request_key: receipt?.requestKey
  })}`),
  method: "GET"
}, options)

export const reserveSectionStage = (
  projectId: string,
  sectionId: string,
  body: ReserveSectionStageRequest,
  options?: AudioStudioRequestOptions
) => request<SectionAudioStage>({
  path: apiPath(`${sectionEditorPath(projectId, sectionId)}/stages`),
  method: "POST",
  headers: JSON_HEADERS,
  body
}, options)

export const uploadSectionStage = async (
  projectId: string,
  sectionId: string,
  stageId: string,
  wav: ArrayBuffer,
  options?: AudioStudioRequestOptions
): Promise<SectionAudioStage> => {
  if (wav.byteLength > MAX_SECTION_SOURCE_BYTES) throw new RangeError("WAV exceeds 64 MiB")
  return requestSectionWav<SectionAudioStage>({
    path: apiPath(`${sectionEditorPath(projectId, sectionId)}/stages/${encodeURIComponent(stageId)}/content`),
    method: "PUT",
    headers: { "Content-Type": "audio/wav" },
    body: wav,
    preferDirect: true
  }, options)
}

export const saveSectionEdit = (
  projectId: string,
  sectionId: string,
  body: SaveSectionEditRequest,
  options?: AudioStudioRequestOptions
) => request<SavedSectionEdit>({
  path: apiPath(`${sectionEditorPath(projectId, sectionId)}/edit`),
  method: "PUT",
  headers: JSON_HEADERS,
  body
}, options)

export const publishSectionMix = (
  projectId: string,
  sectionId: string,
  body: PublishSectionMixRequest,
  options?: AudioStudioRequestOptions
) => request<AudioStudioArtifact>({
  path: apiPath(`${sectionEditorPath(projectId, sectionId)}/mixes`),
  method: "POST",
  headers: JSON_HEADERS,
  body
}, options)

export const changeSectionReady = (
  projectId: string,
  sectionId: string,
  body: ChangeSectionReadyRequest,
  options?: AudioStudioRequestOptions
) => request<SectionReadyState>({
  path: apiPath(`${sectionEditorPath(projectId, sectionId)}/ready`),
  method: "PUT",
  headers: JSON_HEADERS,
  body
}, options)

export const reviewReadyExport = (
  projectId: string,
  omittedSectionIds: string[],
  options?: AudioStudioRequestOptions
) => request<ReadyExportReview>({
  path: apiPath(`${projectPath(projectId)}/ready-export/review`),
  method: "POST",
  headers: JSON_HEADERS,
  body: { omitted_section_ids: omittedSectionIds }
}, options)

export const queueReadyExport = (
  projectId: string,
  body: QueueReadyExportRequest,
  options?: AudioStudioRequestOptions
) => request<AudioStudioJob>({
  path: apiPath(`${projectPath(projectId)}/ready-export`),
  method: "POST",
  headers: JSON_HEADERS,
  body
}, options)

export const getReadyExportJob = (
  projectId: string,
  jobId: string,
  options?: AudioStudioRequestOptions
) => request<AudioStudioJob>({
  path: apiPath(`${projectPath(projectId)}/ready-export/jobs/${encodeURIComponent(jobId)}`),
  method: "GET"
}, options)

export type AudioStudioJob = AudioStudioJobResponse & {
  job_type: string
  target_resource_id: string
  target_revision_id: string
  retry_count: number
  max_retries: number
  result?: Record<string, unknown> | null
  error?: string | null
}
export const listAudioStudioJobs = async (projectId: string, options?: AudioStudioRequestOptions): Promise<AudioStudioJob[]> => {
  const jobs: AudioStudioJob[] = []
  let cursor: { before_id: number; created_before: string } | undefined
  do {
    const page = await request<{ jobs: AudioStudioJob[]; next_before_id: number | null; next_created_before: string | null }>({
      path: apiPath(`${projectPath(projectId)}/jobs${buildQuery({ limit: 100, ...cursor })}`), method: "GET"
    }, options)
    jobs.push(...page.jobs)
    cursor = page.next_before_id != null && page.next_created_before ? { before_id: page.next_before_id, created_before: page.next_created_before } : undefined
  } while (cursor)
  return jobs
}
export const cancelAudioStudioJob = (projectId: string, jobId: string, options?: AudioStudioRequestOptions) =>
  request<AudioStudioJob>({ path: apiPath(`${projectPath(projectId)}/jobs/${encodeURIComponent(jobId)}/cancel`), method: "POST" }, options)

export const getAudioStudioSpeechProviders = async (options?: AudioStudioRequestOptions) =>
  normalizeTtsProvidersResponse(await request<unknown>({ path: "/api/v1/audio/providers", method: "GET" }, options))
export const getAudioStudioVoices = async (provider: string, model: string, options?: AudioStudioRequestOptions) => {
  const custom = extractVoices(await request<unknown>({ path: "/api/v1/audio/voices", method: "GET" }, options))
    .filter((voice) => normalizeTtsProviderKey(voice.provider) === normalizeTtsProviderKey(provider))
    .flatMap((voice) => {
      const id = voice.voice_id ?? voice.id
      return typeof id === "string" && id.trim() ? [{ ...voice, voice_id: id.startsWith("custom:") ? id : `custom:${id}`, name: `Custom: ${voice.name ?? id}` }] : []
    })
  try {
    const builtin = extractVoices(await request<unknown>({ path: apiPath(`/api/v1/audio/voices/catalog${buildQuery({ provider, model })}`), method: "GET" }, options))
    return [...builtin, ...custom]
  } catch (error) {
    // Providers with only user samples have no built-in catalog entry.
    if (typeof error === "object" && error !== null && "status" in error && error.status === 404) {
      options?.assertCurrent?.()
      return custom
    }
    throw error
  }
}
export const getAudioStudioProviders = async (options?: AudioStudioRequestOptions) =>
  request<{ providers: { provider_id: string; supported_kinds: string[] }[] }>({ path: apiPath(`${API_BASE}/providers`), method: "GET" }, options)

type LegacyAudioStudioAdmissionKind = "generation" | "render" | "export"
type LegacyAudioStudioAdmissionBody = AudioStudioGenerationCreateRequest | AudioStudioRenderCreateRequest | AudioStudioExportCreateRequest
export type AudioStudioAdmissionKind = LegacyAudioStudioAdmissionKind | "ready_export"
export type AudioStudioAdmissionBody = LegacyAudioStudioAdmissionBody | QueueReadyExportRequest
export type AudioStudioAdmissionIntent = (
  | { kind: LegacyAudioStudioAdmissionKind; body: LegacyAudioStudioAdmissionBody }
  | { kind: "ready_export"; body: QueueReadyExportRequest; first_submitted_at: number }
) & { job_id?: string }
